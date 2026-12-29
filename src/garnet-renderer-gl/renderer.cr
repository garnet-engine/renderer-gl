require "garnet-graphics"
require "gl/profile"
require "weak_ref"

{% if flag?(:darwin) && !flag?(:ios) %}
  @[Link(framework: "OpenGL")]
  @[Link(framework: "IOSurface")]
  private lib LibMacIOSurfaceGL
    fun cgl_get_current_context = CGLGetCurrentContext : Void*
    fun cgl_tex_image_iosurface_2d = CGLTexImageIOSurface2D(
      ctx : Void*,
      target : UInt32,
      internal_format : UInt32,
      width : Int32,
      height : Int32,
      format : UInt32,
      type : UInt32,
      io_surface : Void*,
      plane : UInt32,
    ) : Int32
  end
{% end %}

module Garnet::OpenGL
  # Whether the renderer checks `glGetError` and framebuffer completeness as it
  # goes. Both force a synchronous round trip to the driver/GPU, so release and
  # web builds skip them unless GARNET_GL_CHECK is set.
  CHECK_ERRORS = {{ !flag?(:release) && !flag?(:wasm32) }} || !ENV["GARNET_GL_CHECK"]?.nil?

  class Device
    getter? closed = false

    def close
      @closed = true
    end
  end

  class NativeTexture
    getter device : Device
    getter handle : ::GL::Texture
    getter info : Graphics::ImageInfo
    getter? bottom_up : Bool
    # Number of mip levels allocated: 1, or the full chain for textures
    # created with `mipmaps: true`.
    getter levels : Int32
    # :nodoc:
    # The `Graphics::StreamingTexture` revision this texture holds.
    property stream_revision = 0_u64

    def initialize(@device, @handle, @info, @bottom_up = false, @levels = 1)
    end
  end

  class TextureSource < Graphics::NativeTextureSource
    getter native : NativeTexture

    def initialize(@native)
    end
  end

  private class DynamicTextureSource < TextureSource
  end

  # OpenGL 3.3 core baseline. Caller owns a current context on this owner thread
  # for the entire lifetime. Owns GL state; do not interleave unmanaged GL calls.
  class Renderer
    private alias Draw2DShaders = Graphics::Shaders::Draw2D

    MASK_UNIT_2D    = Draw2DShaders::BINDINGS["maskImage"].to_u32
    TINT_UNIT_2D    = Draw2DShaders::BINDINGS["vertexTint"].to_u32
    AUX_UNIT_2D     = Draw2DShaders::BINDINGS["auxImage"].to_u32
    DRAW_BINDING_2D = Draw2DShaders::BINDINGS["draw"].to_u32
    # Every 2D fragment stage's own parameter block shares this binding.
    PARAMS_BINDING_2D = Graphics::Draw2DUniforms::PARAMS_BINDING.to_u32

    include Graphics::DynamicTextures(DynamicTextureSource)
    include Graphics::DrawingRenderer
    include Graphics::ResidentCache

    private def maintain_render_storage : Nil
      @shadow_atlas_busy_3d = false
      trim_resident_storage
    end

    private def finish_cache_release : Nil
      # GL texture and standalone buffer deletions are driver-deferred, and
      # slab sub-allocations age through `@slab_free_ring` across presents so
      # live frames never stall on `glFinish`.
      nil
    end

    private def discard_cached_buffer(handle : BufferSlice) : Nil
      if handle.slab
        @deferred_slab_frees << handle
      else
        handle.buffer.delete
      end
      nil
    end

    # OpenGL defers texture storage reclamation until in-flight commands finish.
    private def release_cached_texture(native : NativeTexture) : Nil
      native.handle.delete
      nil
    end

    private SLAB_SIZE      = 4 * 1024 * 1024
    private SLAB_MAX_ALLOC = 512 * 1024

    # Shared GPU buffer sub-allocator for small vertex and index streams.
    # Packs many tiny 2D/3D streams into 1 MiB slabs so drivers that back each
    # GL buffer with a page-aligned shared-memory mapping do not bloat memory.
    private class BufferSlab
      getter buffer : ::GL::Buffer
      getter target : ::GL::Buffer::Target
      getter capacity : Int32
      @free : Array(Tuple(Int32, Int32))
      @used = 0

      def initialize(@target : ::GL::Buffer::Target, @capacity : Int32)
        @buffer = ::GL::Buffer.new
        @buffer.bind(@target) do |_, bound|
          LibGL.buffer_data(bound, LibGL::IntPtr.new(@capacity), Pointer(Void).null, LibGL::DYNAMIC_DRAW)
        end
        @free = [{0, @capacity}]
      end

      def alloc(size : Int32) : Int32?
        aligned = (size + 15) & ~15
        @free.each_with_index do |(offset, avail), idx|
          next if avail < aligned
          if avail == aligned
            @free.delete_at(idx)
          else
            @free[idx] = {offset + aligned, avail - aligned}
          end
          @used += aligned
          return offset
        end
        nil
      end

      def free(offset : Int32, size : Int32) : Nil
        aligned = (size + 15) & ~15
        @used -= aligned
        insert_at = @free.index { |entry| entry[0] > offset } || @free.size
        @free.insert(insert_at, {offset, aligned})
        if insert_at + 1 < @free.size
          cur = @free[insert_at]
          nxt = @free[insert_at + 1]
          if cur[0] + cur[1] == nxt[0]
            @free[insert_at] = {cur[0], cur[1] + nxt[1]}
            @free.delete_at(insert_at + 1)
          end
        end
        if insert_at > 0
          prev = @free[insert_at - 1]
          cur = @free[insert_at]
          if prev[0] + prev[1] == cur[0]
            @free[insert_at - 1] = {prev[0], prev[1] + cur[1]}
            @free.delete_at(insert_at)
          end
        end
      end

      def empty? : Bool
        @used == 0
      end

      def delete : Nil
        @buffer.delete
      end
    end

    private struct BufferSlice
      getter buffer : ::GL::Buffer
      getter offset : Int32
      getter size : Int32
      getter slab : BufferSlab?

      def initialize(@buffer, @offset = 0, @size = 0, @slab = nil)
      end

      def release : Nil
        if s = @slab
          s.free(@offset, @size)
        else
          @buffer.delete
        end
      end
    end

    private class CacheEntry(T)
      getter source : WeakRef(T)
      getter handle : BufferSlice

      def initialize(value : T, @handle)
        @source = WeakRef(T).new(value)
      end
    end

    private class TextureEntry
      getter source : WeakRef(Graphics::TextureResource)
      getter native : NativeTexture

      def initialize(resource : Graphics::TextureResource, @native)
        @source = WeakRef.new(resource)
      end
    end

    getter profile : ::GL::Profile
    @device = Device.new
    @textures = {} of UInt64 => TextureEntry

    @floats = {} of UInt64 => CacheEntry(Graphics::Stream(Float32))
    @indices = {} of UInt64 => CacheEntry(Graphics::Stream(UInt32))
    @float_slabs = [] of BufferSlab
    @index_slabs = [] of BufferSlab
    @deferred_slab_frees = [] of BufferSlice
    @slab_free_ring_1 = [] of BufferSlice
    @slab_free_ring_2 = [] of BufferSlice
    # One linked 2D program per fragment stage, each with `DRAW2D_VERTEX`;
    # `Draw` links at start-up and effects on first use.
    @programs_2d = {} of Graphics::Draw2DStage => ::GL::Program
    @draw_uniforms : ::GL::Buffer?
    @default_paint_uniforms : ::GL::Buffer?
    @staged_2d_bytes = Bytes.empty
    @staged_2d_pos = 0
    @staged_2d_draws = [] of Tuple(Graphics::Draw, NativeTexture, NativeTexture?, NativeTexture?, NativeTexture?, Int32, Int32, Int32)
    # OpenGL keeps NDC y up and clip depth in [-w, w].
    @uniforms_2d = Graphics::Draw2DUniforms.new
    @vao : ::GL::VertexArray
    @context : ::GL::Context
    @gl_get_string : Proc(UInt32, Pointer(UInt8))
    @closed = false
    @max_anisotropy = 1_f32
    @texture_formats = Set(Graphics::TextureFormat).new
    @max_texture_size = 0
    @max_renderbuffer_size = 0
    @owner = Thread.current
    @frame_targets : Graphics::TransientTargets?
    @borrowing_targets = false
    @supports_compute = false
    @compute_programs = {} of String => UInt32
    @storage_buffers = {} of UInt64 => Tuple(WeakRef(Graphics::StorageBuffer), ::GL::Buffer)
    @storage_images = {} of UInt64 => Tuple(WeakRef(Graphics::StorageImage), ::GL::Texture)
    @gpu_timer : GpuTimer? = nil

    def features : Graphics::RendererFeatures
      @supports_compute ? Graphics::RendererFeatures.modern : Graphics::RendererFeatures.compatibility
    end

    # Per-pass hardware GPU timings (`GL_TIMESTAMP` / `GL_TIME_ELAPSED`,
    # `GL_SAMPLES_PASSED`, `GL_PRIMITIVES_GENERATED`) on desktop OpenGL 3.3+,
    # or `nil` on GLES/WebGL.
    def gpu_timings : Graphics::GPUTimings?
      {% if flag?(:wasm32) %}
        nil
      {% else %}
        @gpu_timer.try(&.timings)
      {% end %}
    end

    # Estimated resident OpenGL GPU memory in bytes across cached textures,
    # vertex/index buffer slabs, standalone buffers, and transient targets.
    def vram_bytes : Int64
      total = 0_i64
      @textures.each_value do |entry|
        native = entry.native
        base = native.info.width.to_i64 * native.info.height * native.info.format.bytes_per_pixel
        total += native.levels > 1 ? (base * 4) // 3 : base
      end
      @float_slabs.each { |slab| total += slab.capacity.to_i64 }
      @index_slabs.each { |slab| total += slab.capacity.to_i64 }
      @floats.each_value { |entry| total += entry.handle.size.to_i64 if entry.handle.slab.nil? }
      @indices.each_value { |entry| total += entry.handle.size.to_i64 if entry.handle.slab.nil? }
      if targets = @frame_targets
        total += targets.active_bytes + targets.idle_bytes
      end
      total
    end

    private def end_gpu_timing_frame : Nil
      @gpu_timer.try &.end_frame
    end

    protected def gpu_scope(name : String, *, count_fragments : Bool = true, &)
      if timer = @gpu_timer
        timer.scope(name, count_fragments: count_fragments) { yield }
      else
        yield
      end
    end

    def dispatch_compute(pass : Graphics::ComputePass) : Nil
      check
      {% if flag?(:wasm32) %}
        raise NotImplementedError.new("Compute shaders are not supported on WebGL2")
      {% else %}
        raise NotImplementedError.new("Compute shaders require OpenGL 4.3+") unless @supports_compute
        program = compute_program(pass.shader)
        LibGL.use_program(program)
        temp_ubos = [] of ::GL::Buffer
        begin
          pass.bindings.each do |entry|
            bind_compute_resource(entry.binding.to_u32, entry.resource, temp_ubos)
          end
          @context.dispatch_compute(pass.groups_x.to_u32, pass.groups_y.to_u32, pass.groups_z.to_u32)
          @context.memory_barrier(LibGL::SHADER_STORAGE_BARRIER_BIT | LibGL::SHADER_IMAGE_ACCESS_BARRIER_BIT | LibGL::TEXTURE_FETCH_BARRIER_BIT)
          check_error
        ensure
          LibGL.use_program(0_u32)
          temp_ubos.each(&.delete)
        end
      {% end %}
    end

    def readback_storage(buffer : Graphics::StorageBuffer) : Bytes
      check
      {% if flag?(:wasm32) %}
        buffer.bytes.dup
      {% else %}
        key = Graphics.cache_key(buffer)
        if entry = @storage_buffers[key]?
          if entry[0].value.try(&.same?(buffer))
            result = Bytes.new(buffer.byte_size)
            if buffer.byte_size > 0
              LibGL.bind_buffer(LibGL::SHADER_STORAGE_BUFFER, entry[1].to_unsafe)
              LibGL.get_buffer_sub_data(LibGL::SHADER_STORAGE_BUFFER, LibGL::IntPtr.new(0),
                LibGL::IntPtr.new(buffer.byte_size), result.to_unsafe.as(Void*))
              LibGL.bind_buffer(LibGL::SHADER_STORAGE_BUFFER, 0_u32)
              check_error
            end
            return result
          end
        end
        buffer.bytes.dup
      {% end %}
    end

    {% unless flag?(:wasm32) %}
      private def compute_program(shader : Graphics::ComputeShader) : UInt32
        source = shader.glsl
        key = "#{shader.name}:#{source.hash}"
        @compute_programs[key] ||= begin
          id = LibGL.create_shader(LibGL::COMPUTE_SHADER)
          ptr = source.to_unsafe
          len = source.bytesize
          LibGL.shader_source(id, 1, pointerof(ptr), pointerof(len))
          LibGL.compile_shader(id)
          status = 0
          LibGL.get_shader_iv(id, LibGL::COMPILE_STATUS, pointerof(status))
          if status == 0
            LibGL.delete_shader(id)
            raise Graphics::BackendError.new("OpenGL compute shader compilation failed for #{shader.name}")
          end
          prog_id = LibGL.create_program
          LibGL.attach_shader(prog_id, id)
          LibGL.link_program(prog_id)
          LibGL.delete_shader(id)
          link_status = 0
          LibGL.get_program_iv(prog_id, LibGL::LINK_STATUS, pointerof(link_status))
          if link_status == 0
            LibGL.delete_program(prog_id)
            raise Graphics::BackendError.new("OpenGL compute program link failed for #{shader.name}")
          end
          prog_id
        end
      end

      private def bind_compute_resource(slot : UInt32, resource : Graphics::ComputeBinding::Resource,
                                        temp_ubos : Array(::GL::Buffer)) : Nil
        case resource
        when Bytes
          ubo = ::GL::Buffer.new
          uniform = ::GL::Buffer::Target::Uniform
          uniform.bind_buffer(ubo)
          uniform.buffer_data(LibGL::IntPtr.new(resource.size), resource.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
          uniform.bind_buffer_base(slot, ubo)
          temp_ubos << ubo
        when Graphics::StorageBuffer
          buf = prepare_storage_buffer(resource)
          LibGL.bind_buffer_base(LibGL::SHADER_STORAGE_BUFFER, slot, buf.to_unsafe)
        when Graphics::StorageImage
          tex = prepare_storage_image(resource)
          @context.bind_image_texture(slot, tex, 0, 0_u8, 0, LibGL::READ_WRITE, color_renderbuffer_format(resource.format))
        when Graphics::Texture
          native = prepare(resource)
          @context.active_texture(LibGL::TEXTURE0 + slot)
          native.handle.bind(::GL::Texture::Target::Texture2D)
          @context.active_texture(LibGL::TEXTURE0)
        end
      end

      private def prepare_storage_buffer(buffer : Graphics::StorageBuffer) : ::GL::Buffer
        key = Graphics.cache_key(buffer)
        if entry = @storage_buffers[key]?
          return entry[1] if entry[0].value.try(&.same?(buffer))
          entry[1].delete
          @storage_buffers.delete(key)
        end
        buf = ::GL::Buffer.new
        LibGL.bind_buffer(LibGL::SHADER_STORAGE_BUFFER, buf.to_unsafe)
        alloc = {buffer.byte_size, 4}.max
        ptr = buffer.bytes.empty? ? Pointer(Void).null : buffer.bytes.to_unsafe.as(Void*)
        LibGL.buffer_data(LibGL::SHADER_STORAGE_BUFFER, LibGL::IntPtr.new(alloc), ptr, LibGL::DYNAMIC_COPY)
        LibGL.bind_buffer(LibGL::SHADER_STORAGE_BUFFER, 0_u32)
        @storage_buffers[key] = {WeakRef.new(buffer), buf}
        buf
      end

      private def prepare_storage_image(image : Graphics::StorageImage) : ::GL::Texture
        key = Graphics.cache_key(image)
        if entry = @storage_images[key]?
          return entry[1] if entry[0].value.try(&.same?(image))
          entry[1].delete
          @storage_images.delete(key)
        end
        tex = ::GL::Texture.new
        allocate_color_texture(tex, image.width, image.height, image.format)
        @storage_images[key] = {WeakRef.new(image), tex}
        tex
      end

      # Keep this overload with the compute implementation. WebGL2 uses
      # the generic unsupported native-source path for storage images.
      private def prepare_source(source : Graphics::StorageImageSource, resource) : NativeTexture
        NativeTexture.new(@device, prepare_storage_image(source.image), resource.info)
      end
    {% end %}

    # Color outputs produced in the block may be overwritten by subsequent
    # frames. Present, composite or read them before returning from the block.
    # Outside this scope every render continues to produce a retained image.
    def with_frame_targets(&)
      check
      pool = @frame_targets ||= Graphics::TransientTargets.new(->(image : Graphics::Texture) { destroy_transient(image) })
      mark = pool.checkpoint
      previous = @borrowing_targets
      @borrowing_targets = true
      begin
        render_scope { yield }
      ensure
        @borrowing_targets = previous
        pool.release_since(mark)
      end
    end

    private def frame_output(target : Graphics::RenderTarget, &paint : Graphics::Texture? -> Graphics::Texture)
      pool = @frame_targets
      return paint.call(nil) unless @borrowing_targets && pool
      created = false
      output = pool.acquire(target) do
        created = true
        paint.call(nil)
      end
      created ? output : paint.call(output)
    end

    def initialize
      @context = ::GL::Context.current
      @profile = ::GL::Profile.current
      @gl_get_string = Proc(UInt32, Pointer(UInt8)).new(@context.address("glGetString"), Pointer(Void).null)
      version = @context.string(LibGL::VERSION)
      raise Graphics::Error.new("Renderer requires a current OpenGL context") unless version
      major, minor = parse_version(version)
      if profile.gles?
        raise Graphics::BackendError.new("Renderer requires GLES 3.0 or newer") if major < 3
      else
        raise Graphics::BackendError.new("Renderer requires OpenGL 3.3 or newer") if major < 3 || (major == 3 && minor < 3)
        @supports_compute = major > 4 || (major == 4 && minor >= 3)
      end
      program_2d(Graphics::Draw2DFragment::Draw)
      @vao = ::GL::VertexArray.new
      @max_anisotropy = detect_anisotropy(major, minor)
      @texture_formats = detect_texture_formats(major, minor)
      @max_texture_size = @context.integer(LibGL::MAX_TEXTURE_SIZE)
      @max_renderbuffer_size = @context.integer(LibGL::MAX_RENDERBUFFER_SIZE)
      @gpu_timer = GpuTimer.new unless profile.gles?
      check_error
    end

    # The highest sampler anisotropy this context supports; 1 when neither
    # OpenGL 4.6 nor an anisotropic filtering extension is available.
    # `Sampler3D#anisotropy` and `Sampler#anisotropy` are clamped to it.
    def max_anisotropy : Int32
      @max_anisotropy.to_i
    end

    # GL_TEXTURE_MAX_ANISOTROPY is core in OpenGL 4.6 and otherwise comes
    # from EXT/ARB_texture_filter_anisotropic, under the same enum values.
    private def detect_anisotropy(major : Int32, minor : Int32) : Float32
      supported = !profile.gles? && (major > 4 || (major == 4 && minor >= 6))
      unless supported
        count = @context.integer(LibGL::NUM_EXTENSIONS)
        count.times do |index|
          name = @context.get_stringi(LibGL::EXTENSIONS, index.to_u32)
          next if name.null?
          extension = String.new(name)
          if extension == "GL_EXT_texture_filter_anisotropic" || extension == "GL_ARB_texture_filter_anisotropic"
            supported = true
            break
          end
        end
      end
      return 1_f32 unless supported
      value = 1_f32
      @context.get_floatv(LibGL::MAX_TEXTURE_MAX_ANISOTROPY, pointerof(value))
      check_error
      value < 1_f32 ? 1_f32 : value
    end

    # Whether this context samples *format* natively (sRGB variants
    # included). Textures in other formats are decoded to RGBA8 on the CPU
    # when prepared: BC7 on macOS's OpenGL 4.1, ASTC on most desktops.
    def supports?(format : Graphics::TextureFormat) : Bool
      @texture_formats.includes?(format)
    end

    # The formats the context samples, from its version and extensions
    # (desktop, GLES and the WebGL names Emscripten reports).
    private def detect_texture_formats(major : Int32, minor : Int32) : Set(Graphics::TextureFormat)
      extensions = Set(String).new
      @context.integer(LibGL::NUM_EXTENSIONS).times do |index|
        name = @context.get_stringi(LibGL::EXTENSIONS, index.to_u32)
        extensions << String.new(name) unless name.null?
      end
      has = ->(names : Array(String)) { names.any? { |name| extensions.includes?(name) } }
      desktop = !profile.gles?
      formats = Set{Graphics::TextureFormat::RGBA8, Graphics::TextureFormat::RGBA16F}
      # Desktop GL has sRGB textures (EXT_texture_sRGB) in core; GLES and
      # WebGL need an extension for sRGB S3TC.
      s3tc = has.call(["GL_EXT_texture_compression_s3tc", "GL_WEBGL_compressed_texture_s3tc"]) &&
             (desktop || has.call(["GL_EXT_texture_compression_s3tc_srgb", "GL_WEBGL_compressed_texture_s3tc_srgb"]))
      formats.concat({Graphics::TextureFormat::BC1, Graphics::TextureFormat::BC3}) if s3tc
      if desktop || has.call(["GL_EXT_texture_compression_rgtc", "GL_ARB_texture_compression_rgtc"])
        formats.concat({Graphics::TextureFormat::BC4, Graphics::TextureFormat::BC5})
      end
      if (desktop && (major > 4 || (major == 4 && minor >= 2))) ||
         has.call(["GL_ARB_texture_compression_bptc", "GL_EXT_texture_compression_bptc"])
        formats << Graphics::TextureFormat::BC7
      end
      if (profile.gles? && (major > 3 || (major == 3 && minor >= 2))) ||
         has.call(["GL_KHR_texture_compression_astc_ldr", "GL_WEBGL_compressed_texture_astc"])
        Graphics::TextureFormat.each { |format| formats << format if format.astc? }
      end
      formats
    end

    # The internal format of *format*, its sRGB variant when *srgb* and it
    # has one.
    private def internal_format(format : Graphics::TextureFormat, srgb : Bool) : UInt32
      case format
      when .rgba8?    then srgb ? LibGL::SRGB8_ALPHA8 : LibGL::RGBA8
      when .rgba16_f? then LibGL::RGBA16F
      when .bc1?      then srgb ? 0x8C4D_u32 : 0x83F1_u32 # (S)RGB(_ALPHA)_S3TC_DXT1
      when .bc3?      then srgb ? 0x8C4F_u32 : 0x83F3_u32 # (S)RGB(_ALPHA)_S3TC_DXT5
      when .bc4?      then 0x8DBB_u32                     # RED_RGTC1
      when .bc5?      then 0x8DBD_u32                     # RG_RGTC2
      when .bc7?      then srgb ? 0x8E8D_u32 : 0x8E8C_u32 # (SRGB_ALPHA|RGBA)_BPTC_UNORM
      else
        index = (format.value - Graphics::TextureFormat::ASTC4x4.value).to_u32
        (srgb ? 0x93D0_u32 : 0x93B0_u32) + index # (SRGB8_ALPHA8|RGBA)_ASTC_WxH_KHR
      end
    end

    # GL minification filter combining *filter* with *mip* sampling.
    private def min_filter(filter : Graphics::Filter, mip : Graphics::MipFilter) : Int32
      value = case mip
              in .none?    then filter.nearest? ? LibGL::NEAREST : LibGL::LINEAR
              in .nearest? then filter.nearest? ? LibGL::NEAREST_MIPMAP_NEAREST : LibGL::LINEAR_MIPMAP_NEAREST
              in .linear?  then filter.nearest? ? LibGL::NEAREST_MIPMAP_LINEAR : LibGL::LINEAR_MIPMAP_LINEAR
              end
      value.to_i32
    end

    private def anisotropy(requested : Int32) : Float32
      requested.to_f32.clamp(1_f32, @max_anisotropy)
    end

    # Fills levels 1 and below of the texture bound to TEXTURE_2D from
    # level 0. GL filters SRGB8_ALPHA8 levels in linear light.
    private def generate_mipmaps(native : NativeTexture) : Nil
      return if native.levels <= 1
      native.handle.bind(::GL::Texture::Target::Texture2D) do |_, target|
        target.generate_mipmap
        check_error
      end
    end

    private def parse_version(version : String) : Tuple(Int32, Int32)
      version.split.each do |part|
        major, _, rest = part.partition('.')
        if (first = major.to_i?) && (second = rest.to_i?(strict: false))
          return {first, second}
        end
      end
      raise Graphics::BackendError.new("Unrecognized GL version: #{version}")
    end

    def cached_texture_count : Int32
      @textures.size
    end

    def cached_stream_count : Int32
      @floats.size + @indices.size
    end

    # Each render creates a distinct retained GPU output; readback is explicit.
    def render(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget) : Graphics::Texture
      check
      render_scope { frame_output(target) { |destination| render_into(draws, target, destination) } }
    end

    private def allocate_color_texture(texture : ::GL::Texture, width : Int32, height : Int32, format : Graphics::ColorFormat) : Nil
      if format.rgba8?
        texture.rgba8(width, height)
        return
      end
      internal, pixel_fmt, pixel_type = case format
                                        in .rgba16_f?      then {LibGL::RGBA16F, LibGL::RGBA, LibGL::HALF_FLOAT}
                                        in .r8?            then {LibGL::R8, LibGL::RED, LibGL::UNSIGNED_BYTE}
                                        in .rg8?           then {LibGL::RG8, LibGL::RG, LibGL::UNSIGNED_BYTE}
                                        in .rg16_f?        then {LibGL::RG16F, LibGL::RG, LibGL::HALF_FLOAT}
                                        in .r11_g11_b10_f? then {LibGL::R11F_G11F_B10F, LibGL::RGB, LibGL::UNSIGNED_INT_10F_11F_11F_REV}
                                        in .rgba8?         then {LibGL::RGBA8, LibGL::RGBA, LibGL::UNSIGNED_BYTE}
                                        end
      texture.bind(::GL::Texture::Target::Texture2D) do
        LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, internal.to_i32, width, height, 0,
          pixel_fmt, pixel_type, Pointer(Void).null)
        texture.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
        texture.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
        texture.parameter(LibGL::TEXTURE_WRAP_S, LibGL::CLAMP_TO_EDGE.to_i32)
        texture.parameter(LibGL::TEXTURE_WRAP_T, LibGL::CLAMP_TO_EDGE.to_i32)
      end
    end

    private def color_renderbuffer_format(format : Graphics::ColorFormat) : UInt32
      case format
      in .rgba8?         then LibGL::RGBA8
      in .rgba16_f?      then LibGL::RGBA16F
      in .r8?            then LibGL::R8
      in .rg8?           then LibGL::RG8
      in .rg16_f?        then LibGL::RG16F
      in .r11_g11_b10_f? then LibGL::R11F_G11F_B10F
      end
    end

    private def render_into(draws : Enumerable(Graphics::Draw), target : Graphics::RenderTarget, destination : Graphics::Texture?) : Graphics::Texture
      check
      raise ArgumentError.new("Render target exceeds device texture limit") if target.width > @max_texture_size || target.height > @max_texture_size
      texture = nil.as(::GL::Texture?)
      begin
        texture = destination ? prepare(destination).handle : ::GL::Texture.new
        allocate_color_texture(texture, target.width, target.height, target.format) unless destination
        bind_fbo_for_texture_2d(texture)
        gpu_scope(@__pass_hint || "2d") { paint(draws, target.width, target.height) }
        check_error
        return destination if destination
        info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
          alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
        native = track(texture, info, bottom_up: true)

        self.texture(native)
      rescue error
        if !destination && (tex = texture)
          release_fbo_for_texture_2d(tex.to_unsafe)
          tex.delete
        end
        raise error
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
      end
    end

    # Queries cache residency on the device owner without decoding or uploading.
    def prepared?(texture : Graphics::Texture) : Bool
      check
      resource = texture.resource
      if source = resource.source.as?(TextureSource)
        return source.native.device.same?(@device)
      end
      !!@textures[Graphics.cache_key(resource)]?.try(&.source.value.try(&.same?(resource)))
    end

    def prepare(texture : Graphics::Texture) : NativeTexture
      check
      resource = texture.resource
      if source = resource.source.as?(Graphics::NativeTextureSource)
        return prepare_source(source, resource)
      end
      if entry = @textures[Graphics.cache_key(resource)]?
        if entry.source.value.try(&.same?(resource))
          cache_texture(resource)
          return entry.native
        end
        @textures.delete(Graphics.cache_key(resource))
        resource_residency.remove({0_u8, Graphics.cache_key(resource)})
      end
      native = prepare_source(resource.source, resource)
      @textures[Graphics.cache_key(resource)] = TextureEntry.new(resource, native)
      cache_texture(resource)
      native
    end

    def texture(native : NativeTexture) : Graphics::Texture
      check_native(native)
      Graphics::Texture.new(Graphics::TextureResource.new(native.info, TextureSource.new(native)))
    end

    # Allocates a writable RGBA8 texture owned by this renderer. Upload before sampling.
    def dynamic_texture(width : Int32, height : Int32, *, color_space = Graphics::ColorSpace::SRGB,
                        alpha_mode = Graphics::AlphaMode::Straight) : Graphics::Texture
      check
      info = Graphics::ImageInfo.new(width, height, color_space: color_space, alpha_mode: alpha_mode)
      Graphics::Texture.new(Graphics::TextureResource.new(info, DynamicTextureSource.new(allocate_dynamic(info))))
    end

    private def allocate_dynamic(info : Graphics::ImageInfo, levels = 1) : NativeTexture
      raise ArgumentError.new("Image exceeds device texture limit") if info.width > @max_texture_size || info.height > @max_texture_size
      name = ::GL::Texture.new
      begin
        case info.format
        when Graphics::ColorFormat::R8
          name.bind(::GL::Texture::Target::Texture2D) do
            @context.pixel_storei(LibGL::UNPACK_ALIGNMENT, 1)
            @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, 0)
            LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, 0x8229_i32, info.width, info.height, 0, 0x1903_u32, LibGL::UNSIGNED_BYTE, Pointer(Void).null)
          end
        when Graphics::ColorFormat::RG8
          name.bind(::GL::Texture::Target::Texture2D) do
            @context.pixel_storei(LibGL::UNPACK_ALIGNMENT, 1)
            @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, 0)
            LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, 0x822B_i32, info.width, info.height, 0, 0x8227_u32, LibGL::UNSIGNED_BYTE, Pointer(Void).null)
          end
        else
          name.rgba8(info.width, info.height, srgb: info.color_space.srgb?)
        end
        check_error
        track(name, info, levels: levels)
      rescue error
        name.delete
        raise error
      end
    end

    private def copy_dynamic(native : NativeTexture) : NativeTexture
      info = native.info
      name = ::GL::Texture.new
      begin
        name.rgba8(info.width, info.height, srgb: info.color_space.srgb?)
        framebuffer = ::GL::Framebuffer.new
        framebuffer.attach(native.handle)
        raise Graphics::BackendError.new("Incomplete texture copy framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        name.bind(::GL::Texture::Target::Texture2D) do |_, target|
          target.copy_tex_sub_image2_d(0, 0, 0, 0, 0, info.width, info.height)
          check_error
        end
        track(name, info)
      rescue error
        name.delete
        raise error
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
        framebuffer.try(&.delete)
      end
    end

    # Replaces packed RGBA8 pixels in a top-left-origin rectangle without changing the texture.
    # *stride* is the source row pitch in bytes. Padding after the final row is optional.
    def update_texture(texture : Graphics::Texture, pixels : Bytes, *, x : Int32 = 0, y : Int32 = 0,
                       width : Int32 = texture.width, height : Int32 = texture.height, stride : Int32? = nil) : Nil
      native = dynamic_native(texture)
      upload = Graphics::PixelUpload.new(native.info, pixels, x, y, width, height, stride)
      upload_pixels(native, upload, pixels, x, y, width, height)
    end

    private def upload_pixels(native : NativeTexture, upload : Graphics::PixelUpload, pixels : Bytes,
                              x : Int32, y : Int32, width : Int32, height : Int32) : Nil
      bpp = native.info.format.bytes_per_pixel
      gl_fmt = case native.info.format
               when Graphics::ColorFormat::R8  then 0x1903_u32 # GL_RED
               when Graphics::ColorFormat::RG8 then 0x8227_u32 # GL_RG
               else                                 LibGL::RGBA
               end
      pitch = upload.stride
      if pitch % bpp != 0
        pixels = upload.packed
        pitch = upload.row
      end
      native.handle.bind(::GL::Texture::Target::Texture2D) do |_, target|
        @context.pixel_storei(LibGL::UNPACK_ALIGNMENT, 1)
        @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, pitch // bpp)
        begin
          target.tex_sub_image2_d(0, x, y, width, height, gl_fmt, LibGL::UNSIGNED_BYTE, pixels.to_unsafe.as(Void*))
          check_error
        ensure
          @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, 0)
          ::GL.keep_alive(pixels)
        end
      end
      nil
    end

    # Captures the default framebuffer after presentation and before swapping.
    # *width* and *height* are framebuffer pixels, not logical window units.
    def capture_frame(width : Int32, height : Int32) : Graphics::Image
      check
      info = Graphics::ImageInfo.new(width, height)
      ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
      pixels = @context.read_rgba8(0, 0, width, height)
      check_error
      stride = info.row_stride
      if height > 1
        row_buf = Bytes.new(stride)
        half = height // 2
        half.times do |y|
          top = pixels[y * stride, stride]
          bot = pixels[(height - 1 - y) * stride, stride]
          row_buf.copy_from(top)
          top.copy_from(bot)
          bot.copy_from(row_buf)
        end
      end
      Graphics::Image.new(width, height, pixels)
    end

    def readback(texture : Graphics::Texture) : Graphics::Image
      raise ArgumentError.new("Tone map before RGBA8 readback") unless texture.resource.info.format.rgba8?
      native = prepare(texture)
      info = native.info
      framebuffer = nil.as(::GL::Framebuffer?)
      begin
        framebuffer = ::GL::Framebuffer.new
        framebuffer.attach(native.handle)
        raise Graphics::BackendError.new("Incomplete readback framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        stride = info.width * 4
        pixels = @context.read_rgba8(0, 0, info.width, info.height)
        check_error
        if native.bottom_up? && info.height > 1
          row_buf = Bytes.new(stride)
          half = info.height // 2
          half.times do |y|
            top = pixels[y * stride, stride]
            bot = pixels[(info.height - 1 - y) * stride, stride]
            row_buf.copy_from(top)
            top.copy_from(bot)
            bot.copy_from(row_buf)
          end
        end
        Graphics::Image.new(info.width, info.height, pixels, color_space: info.color_space, alpha_mode: info.alpha_mode)
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
        framebuffer.try(&.delete)
      end
    end

    # Positions are clip-space after transform. Surface sizing belongs to host.
    def present(texture : Graphics::Texture, width : Int32, height : Int32)
      present([surface_draw(texture)], width, height)
    end

    def present(draws : Enumerable(Graphics::Draw), width : Int32, height : Int32)
      check
      return if width <= 0 || height <= 0
      pass_hint = @__pass_hint
      if pass_hint && @__frame_profiler.try(&.recording?)
        profile_2d_pass(pass_hint, Graphics::RenderTarget.new(width, height), draws) do
          paint_screen(draws, width, height, pass_hint)
        end
      else
        paint_screen(draws, width, height, pass_hint)
      end
      advance_deferred_slab_frees
      auto_collect
    end

    private def paint_screen(draws, width, height, pass_hint) : Nil
      # Explicit releases wait a whole present, then `glFinish` before deletion.
      release_cycle do
        render_scope do
          ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
          # Enable conversion on sRGB-capable default framebuffers.
          @context.enable(0x8DB9_u32) unless profile.gles? # GL_FRAMEBUFFER_SRGB (missing in old bindings)
          if pass_hint
            gpu_scope(pass_hint, count_fragments: false) { paint(draws, width, height, screen: true) }
          else
            paint(draws, width, height, screen: true)
          end
          check_error
        end
      end
    end

    # Non-blocking periodic cache sweep used by `auto_collect`: deletes dead GL
    # textures and standalone buffers immediately (driver-deferred by OpenGL)
    # and routes dead slab slices through the multi-frame ring so live frames
    # never stall on `glFinish`.
    private def collect_automatic : Nil
      check
      @textures.reject! do |key, entry|
        dead = entry.source.value.nil?
        if dead
          resource_residency.remove({0_u8, key})
          release_fbo_for_texture_2d(entry.native.handle.to_unsafe)
          entry.native.handle.delete
        end
        dead
      end
      @context.collect_garbage
      collect_streams_deferred(@floats, 1_u8)
      collect_streams_deferred(@indices, 2_u8)
      trim_buffer_slabs(@float_slabs)
      trim_buffer_slabs(@index_slabs)
      trim_resident_storage
    end

    # Safe conservative baseline: wait for GPU completion before synchronous
    # slab reuse. Call at maintenance points even when the scene isn't repainting.
    def collect
      check
      has_slab_work = !@deferred_slab_frees.empty? || !@slab_free_ring_1.empty? || !@slab_free_ring_2.empty? ||
                      @floats.any? { |_, entry| entry.source.value.nil? && !entry.handle.slab.nil? } ||
                      @indices.any? { |_, entry| entry.source.value.nil? && !entry.handle.slab.nil? }
      @context.finish if has_slab_work
      flush_deferred_slab_frees
      @textures.reject! do |key, entry|
        dead = entry.source.value.nil?
        if dead
          resource_residency.remove({0_u8, key})
          release_fbo_for_texture_2d(entry.native.handle.to_unsafe)
          entry.native.handle.delete
        end
        dead
      end
      @context.collect_garbage
      collect_streams(@floats, 1_u8)
      collect_streams(@indices, 2_u8)
      @storage_buffers.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].delete if dead
        dead
      end
      @storage_images.reject! do |_, entry|
        dead = entry[0].value.nil?
        entry[1].delete if dead
        dead
      end
      trim_buffer_slabs(@float_slabs)
      trim_buffer_slabs(@index_slabs)
      trim_resident_storage
    end

    def evict
      check
      @context.finish
      @deferred_slab_frees.clear
      @slab_free_ring_1.clear
      @slab_free_ring_2.clear
      clear_transient_targets
      @frame_targets.try(&.clear)
      @fbo_for_tex_2d.each_value(&.delete)
      @fbo_for_tex_2d.clear
      clear_shadow_atlas_cache_3d
      @textures.clear
      @storage_buffers.each_value(&.[1].delete)
      @storage_buffers.clear
      @storage_images.each_value(&.[1].delete)
      @storage_images.clear
      @context.collect_garbage
      delete_streams(@floats)
      delete_streams(@indices)
      delete_buffer_slabs(@float_slabs)
      delete_buffer_slabs(@index_slabs)
      resource_residency.clear
    end

    private def destroy_transient(texture : Graphics::Texture) : Nil
      handle = prepare(texture).handle
      release_fbo_for_texture_2d(handle.to_unsafe)
      handle.delete
      nil
    end

    private def release_untracked_texture(value) : Bool
      return false unless value.is_a?(Graphics::TextureResource)
      source = value.source
      return false unless source.is_a?(TextureSource)
      native = source.native
      return false unless native.device.same?(@device)
      release_fbo_for_texture_2d(native.handle.to_unsafe)
      native.handle.delete
      true
    end

    # Reports whether `#close` has run.
    def closed? : Bool
      @closed
    end

    # Releases the renderer's GPU resources on its owner thread. Repeated
    # calls have no effect; later rendering raises `Graphics::ClosedError`.
    def close
      return if @closed
      drop_releases
      evict
      close_3d
      @gpu_timer.try &.close
      @gpu_timer = nil
      @device.close
      @vao.clear_buffers
      @vao.delete
      @programs_2d.each_value(&.delete)
      @programs_2d.clear
      {% unless flag?(:wasm32) %}
        @compute_programs.each_value { |prog_id| LibGL.delete_program(prog_id) }
      {% end %}
      @compute_programs.clear
      @draw_uniforms.try &.delete
      @default_paint_uniforms.try &.delete
      @staged_2d_draws.clear
      @fbo_2d_pool.each(&.delete)
      @fbo_2d_pool.clear
      @fbo_for_tex_2d.each_value(&.delete)
      @fbo_for_tex_2d.clear
      @context.collect_garbage
      @closed = true
    end

    @fbo_2d_pool = [] of ::GL::Framebuffer
    @fbo_for_tex_2d = {} of UInt32 => ::GL::Framebuffer

    # Keeps one pre-attached FBO per color texture so multi-pass post chains
    # (such as the 15-pass bloom pyramid) switch FBOs without mutating FBO
    # attachments on every pass, avoiding driver render-pass invalidation.
    private def bind_fbo_for_texture_2d(texture : ::GL::Texture) : Nil
      tex_id = texture.to_unsafe
      if existing = @fbo_for_tex_2d[tex_id]?
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).bind_framebuffer(existing)
        return
      end
      if @fbo_for_tex_2d.size >= 64
        _, oldest = @fbo_for_tex_2d.shift
        oldest.delete
      end
      fbo = ::GL::Framebuffer.new
      fbo.attach(texture)
      raise Graphics::BackendError.new("Incomplete graphics framebuffer") if CHECK_ERRORS && !fbo.complete?
      @fbo_for_tex_2d[tex_id] = fbo
    end

    private def release_fbo_for_texture_2d(tex_id : UInt32) : Nil
      @fbo_for_tex_2d.delete(tex_id).try(&.delete)
    end

    private def acquire_fbo_2d : ::GL::Framebuffer
      @fbo_2d_pool.pop? || ::GL::Framebuffer.new
    end

    private def release_fbo_2d(fbo : ::GL::Framebuffer) : Nil
      if @fbo_2d_pool.size < 8
        @fbo_2d_pool << fbo
      else
        fbo.delete
      end
    end

    # Stream uploads reuse one scratch buffer.
    @upload_scratch = Bytes.empty

    private def check
      raise Graphics::ClosedError.new("Renderer is closed") if @closed
      raise Graphics::Error.new("Renderer used outside owner thread") unless Thread.current == @owner
      return if render_storage_active?
      raise Graphics::Error.new("Renderer requires its current context") if @gl_get_string.call(LibGL::VERSION).null?
    end

    private def check_error
      return unless CHECK_ERRORS
      error = @context.get_error
      raise Graphics::BackendError.new("OpenGL error 0x#{error.to_s(16)}") unless error == LibGL::NO_ERROR
    end

    private def supports_drawing_scissor? : Bool
      true
    end

    private def paint(draws, width, height, screen = false)
      # GLES default framebuffers (WebGL's above all) have no
      # GL_FRAMEBUFFER_SRGB, so the screen pass encodes linear color itself.
      encode_output = screen && profile.gles?
      align = uniform_alignment_2d
      staged = @staged_2d_draws
      staged.clear
      @staged_2d_pos = 0
      # Prepare textures and pack every 2D draw's uniform blocks into one
      # stream upload before binding render state for the pass.
      draws.each do |draw|
        material = draw.material
        mesh = draw.mesh
        native = prepare(material.region.texture)
        mask_native = material.secondary_texture.try { |secondary| prepare(secondary) }
        tint_native = mesh.vertex_tint.try { |tint| prepare(tint.texture) }
        aux_native = material.aux_texture.try { |aux| prepare(aux) }
        uniforms = @uniforms_2d.draw(draw, native.info, mask_native.try(&.info), image_bottom_up: native.bottom_up?,
          mask_bottom_up: mask_native.try(&.bottom_up?) || false, vertex_tint: !mesh.vertex_tint.nil?,
          encode_output: encode_output, aux_bottom_up: aux_native.try(&.bottom_up?) || false)
        draw_offset = stage_uniform_2d(uniforms, align)
        params = @uniforms_2d.params
        params_offset, params_size = if params.empty?
                                       {-2, 0}
                                     elsif @uniforms_2d.default_paint_params?
                                       {-1, params.size}
                                     else
                                       {stage_uniform_2d(params, align), params.size}
                                     end
        staged << {draw, native, mask_native, tint_native, aux_native, draw_offset, params_offset, params_size}
      end

      uniform = ::GL::Buffer::Target::Uniform
      draw_ubo = @draw_uniforms
      if @staged_2d_pos > 0
        draw_ubo ||= (@draw_uniforms = ::GL::Buffer.new)
        uniform.bind_buffer(draw_ubo)
        uniform.buffer_data(LibGL::IntPtr.new(@staged_2d_pos), @staged_2d_bytes.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
      end

      @context.disable(0x8DB9_u32) unless screen || profile.gles?
      @context.viewport(0, 0, width, height)
      @context.disable(LibGL::DEPTH_TEST)
      @context.disable(LibGL::CULL_FACE)
      @context.disable(LibGL::SCISSOR_TEST)
      fullscreen_overwrite = draws.is_a?(Indexable(Graphics::Draw)) && draws.size == 1 && begin
        d0 = draws.unsafe_fetch(0)
        d0.mesh.positions.same?(Graphics::Drawing::QUAD.positions) &&
        d0.transform == SURFACE_DRAW_TRANSFORM &&
        d0.drawing_scissor.nil? &&
        d0.blend.source_over?
      end
      if fullscreen_overwrite
        # A single SourceOver fullscreen quad over (0,0,0,0) writes src
        # verbatim, so skipping glClear + GL_BLEND avoids clear + RMW bandwidth.
        @context.disable(LibGL::BLEND)
      else
        @context.enable(LibGL::BLEND)
        @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
        @context.clear_color(0_f32, 0_f32, 0_f32, 0_f32)
        @context.clear(LibGL::COLOR_BUFFER_BIT)
      end
      last_fragment : Graphics::Draw2DStage? = nil
      @vao.bind
      # Texture parameters filter 2D draws; drop sampler objects 3D passes bound.
      empty_sampler = ::GL::Sampler.new(0_u32)
      @context.bind_sampler(0_u32, empty_sampler)
      @context.bind_sampler(MASK_UNIT_2D, empty_sampler)
      @context.bind_sampler(TINT_UNIT_2D, empty_sampler)
      @context.active_texture(LibGL::TEXTURE0)
      scissor = nil.as(Graphics::DrawingScissor?)
      last_blend : Graphics::DirectBlend? = Graphics::DirectBlend::SourceOver
      last_mesh_key : Tuple(UInt64, UInt64, UInt64)? = nil
      last_index_offset = 0
      last_tex_id : UInt64? = nil
      last_tex_sampler : Tuple(UInt64, Graphics::Filter, Graphics::MipFilter, Int32)? = nil
      last_mask_key : Tuple(UInt64, Bool)? = nil
      last_tint_key : UInt64? = nil
      last_aux_key : Tuple(UInt64, Bool)? = nil
      last_params_default = false
      draw_size = LibGL::IntPtr.new(Draw2DShaders::Draw2D::SIZE)
      staged.each do |entry|
        draw, native, mask_native, tint_native, aux_native, draw_offset, params_offset, params_size = entry
        if (clip = draw.drawing_scissor) != scissor
          if clip
            @context.enable(LibGL::SCISSOR_TEST) unless scissor
            @context.scissor(clip.left, height - clip.bottom, clip.right - clip.left, clip.bottom - clip.top)
          else
            @context.disable(LibGL::SCISSOR_TEST)
          end
          scissor = clip
        end
        material = draw.material
        mesh = draw.mesh
        unless draw.blend == last_blend
          source, destination, alpha_destination = case draw.blend
                                                   when .additive?
                                                     {LibGL::ONE, LibGL::ONE, LibGL::ONE}
                                                   when .multiply?
                                                     {LibGL::DST_COLOR, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   when .screen?
                                                     {LibGL::ONE, LibGL::ONE_MINUS_SRC_COLOR, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   else
                                                     {LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE_MINUS_SRC_ALPHA}
                                                   end
          @context.blend_func_separate(source, destination, LibGL::ONE, alpha_destination)
          last_blend = draw.blend
        end

        mesh_key = {Graphics.cache_key(mesh.positions), Graphics.cache_key(mesh.uvs), Graphics.cache_key(mesh.indices)}
        unless mesh_key == last_mesh_key
          bind_attribute(0_u32, mesh.positions)
          bind_attribute(1_u32, mesh.uvs)
          idx_slice = upload(mesh.indices, @indices)
          @vao.index_buffer = idx_slice.buffer
          last_index_offset = idx_slice.offset
          last_mesh_key = mesh_key
        end
        # Units the draw leaves unused hold its image, so every sampler the
        # program declares has a complete texture.
        mask_handle = (mask_native || native).handle
        mask_key = {Graphics.cache_key(mask_handle), !mask_native.nil?}
        if mask_key != last_mask_key
          @context.active_texture(LibGL::TEXTURE0 + MASK_UNIT_2D)
          mask_handle.bind(::GL::Texture::Target::Texture2D)
          if mask_native
            mask_handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::LINEAR.to_i32)
            mask_handle.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::LINEAR.to_i32)
          end
          @context.active_texture(LibGL::TEXTURE0)
          last_mask_key = mask_key
        end
        tint_handle = (tint_native || native).handle
        tint_key = Graphics.cache_key(tint_handle)
        if tint_key != last_tint_key
          @context.active_texture(LibGL::TEXTURE0 + TINT_UNIT_2D)
          tint_handle.bind(::GL::Texture::Target::Texture2D)
          # Tints have one level; texel fetches need it complete.
          tint_handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32) if tint_native
          @context.active_texture(LibGL::TEXTURE0)
          last_tint_key = tint_key
        end
        aux_handle = (aux_native || native).handle
        aux_key = {Graphics.cache_key(aux_handle), !aux_native.nil?}
        if aux_key != last_aux_key
          @context.active_texture(LibGL::TEXTURE0 + AUX_UNIT_2D)
          aux_handle.bind(::GL::Texture::Target::Texture2D)
          if aux_native
            aux_handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
            aux_handle.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
          end
          @context.active_texture(LibGL::TEXTURE0)
          last_aux_key = aux_key
        end
        tex_id = Graphics.cache_key(native.handle)
        if tex_id != last_tex_id
          native.handle.bind(::GL::Texture::Target::Texture2D)
          last_tex_id = tex_id
        end
        sampler = material.sampler
        # Image patterns address texels themselves and keep to level 0.
        mip = native.levels > 1 && !material.pattern ? sampler.mip : Graphics::MipFilter::None
        sampler_key = {tex_id, sampler.filter, mip, sampler.anisotropy}
        if sampler_key != last_tex_sampler
          native.handle.parameter(LibGL::TEXTURE_MIN_FILTER, min_filter(sampler.filter, mip))
          native.handle.parameter(LibGL::TEXTURE_MAG_FILTER, (sampler.filter.nearest? ? LibGL::NEAREST : LibGL::LINEAR).to_i32)
          if @max_anisotropy > 1_f32
            ::GL::Texture::Target::Texture2D.tex_parameterf(LibGL::TEXTURE_MAX_ANISOTROPY, mip.none? ? 1_f32 : anisotropy(sampler.anisotropy))
          end
          native.handle.parameter(LibGL::TEXTURE_WRAP_S, LibGL::CLAMP_TO_EDGE.to_i32)
          native.handle.parameter(LibGL::TEXTURE_WRAP_T, LibGL::CLAMP_TO_EDGE.to_i32)
          last_tex_sampler = sampler_key
        end
        fragment = Graphics::Draw2DFragment.stage_for(material)
        unless fragment == last_fragment
          program_2d(fragment).use
          last_fragment = fragment
        end
        {% if flag?(:wasm32) %}
          uniform.bind_buffer_range(DRAW_BINDING_2D, draw_ubo.not_nil!, LibGL::IntPtr.new(draw_offset), draw_size)
          if params_offset == -1
            unless last_params_default
              uniform.bind_buffer_base(PARAMS_BINDING_2D, default_paint_uniforms)
              last_params_default = true
            end
          elsif params_offset >= 0
            uniform.bind_buffer_range(PARAMS_BINDING_2D, draw_ubo.not_nil!, LibGL::IntPtr.new(params_offset), LibGL::IntPtr.new(params_size))
            last_params_default = false
          end
        {% else %}
          LibGL.bind_buffer_range(LibGL::UNIFORM_BUFFER, DRAW_BINDING_2D, draw_ubo.not_nil!.to_unsafe, LibGL::IntPtr.new(draw_offset), draw_size)
          if params_offset == -1
            unless last_params_default
              LibGL.bind_buffer_base(LibGL::UNIFORM_BUFFER, PARAMS_BINDING_2D, default_paint_uniforms.to_unsafe)
              last_params_default = true
            end
          elsif params_offset >= 0
            LibGL.bind_buffer_range(LibGL::UNIFORM_BUFFER, PARAMS_BINDING_2D, draw_ubo.not_nil!.to_unsafe, LibGL::IntPtr.new(params_offset), LibGL::IntPtr.new(params_size))
            last_params_default = false
          end
        {% end %}
        @context.draw_elements(LibGL::TRIANGLES, mesh.index_count, LibGL::UNSIGNED_INT, last_index_offset)
      end
      @context.disable(LibGL::SCISSOR_TEST) if scissor
      @vao.unbind
      ::GL::Program.unuse
    ensure
      @staged_2d_draws.clear
    end

    @custom_programs_2d = {} of String => ::GL::Program

    # The linked program that draws 2D *fragment* stages.
    private def program_2d(fragment : Graphics::Draw2DStage) : ::GL::Program
      if fragment.is_a?(Graphics::Fragment2D)
        key = profile.gles? ? fragment.essl : fragment.glsl
        @custom_programs_2d[key] ||= screen_program_3d(Draw2DShaders::DRAW2D_VERTEX, fragment, Draw2DShaders::BINDINGS)
      else
        @programs_2d[fragment] ||= screen_program_3d(Draw2DShaders::DRAW2D_VERTEX, fragment.shader, Draw2DShaders::BINDINGS)
      end
    end

    private def uniform_alignment_2d : Int32
      alignment = @uniform_alignment_3d
      if alignment == 0
        alignment = @uniform_alignment_3d = {@context.integer(LibGL::UNIFORM_BUFFER_OFFSET_ALIGNMENT), 16}.max
      end
      alignment
    end

    private def stage_uniform_2d(bytes : Bytes, align : Int32) : Int32
      offset = @staged_2d_pos
      aligned_size = ((bytes.size + align - 1) // align) * align
      needed = offset + aligned_size
      if needed > @staged_2d_bytes.size
        cap = {@staged_2d_bytes.size * 2, 16 * 1024}.max
        while cap < needed
          cap *= 2
        end
        grown = Bytes.new(cap)
        grown.copy_from(@staged_2d_bytes.to_unsafe, offset) if offset > 0
        @staged_2d_bytes = grown
      end
      (@staged_2d_bytes + offset).copy_from(bytes)
      @staged_2d_pos = needed
      offset
    end

    private def default_paint_uniforms : ::GL::Buffer
      @default_paint_uniforms ||= begin
        buffer = ::GL::Buffer.new
        zeros = Bytes.new(Draw2DShaders::Draw2DPaint::SIZE, 0_u8)
        uniform = ::GL::Buffer::Target::Uniform
        uniform.bind_buffer(buffer)
        uniform.buffer_data(LibGL::IntPtr.new(zeros.size), zeros.to_unsafe.as(Void*), LibGL::STATIC_DRAW)
        buffer
      end
    end

    private def bind_attribute(location : UInt32, stream : Graphics::Stream(Float32))
      slice = upload(stream, @floats)
      @vao.attribute_buffer(location, slice.buffer, 2, LibGL::FLOAT, offset: slice.offset)
    end

    # Index streams (UInt32) go to the element-array target: WebGL fixes a
    # buffer's target at its first bind, so indices first uploaded as vertex
    # data could never be bound as indices.
    private def upload(stream : Graphics::Stream(T), cache) : BufferSlice forall T
      target = T == UInt32 ? ::GL::Buffer::Target::ElementArray : ::GL::Buffer::Target::Array
      key = Graphics.cache_key(stream)
      if entry = cache[key]?
        if entry.source.value.try(&.same?(stream))
          cache_stream(stream)
          return entry.handle
        end
        old = entry.handle
        if old.slab
          @deferred_slab_frees << old
        else
          old.buffer.delete
        end
        cache.delete(key)
        forget_stream(stream)
      end
      byte_len = stream.size * sizeof(T)
      {% unless flag?(:wasm32) %}
        if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian && byte_len > 0 && byte_len <= SLAB_MAX_ALLOC
          slabs = target == ::GL::Buffer::Target::ElementArray ? @index_slabs : @float_slabs
          slab = nil.as(BufferSlab?)
          offset = nil.as(Int32?)
          slabs.each do |candidate|
            if allocated = candidate.alloc(byte_len)
              slab = candidate
              offset = allocated
              break
            end
          end
          unless slab && offset
            cap = (256 * 1024) << {slabs.size, 4}.min
            cap = SLAB_SIZE if cap > SLAB_SIZE || cap < byte_len
            created = BufferSlab.new(target, cap)
            slabs << created
            slab = created
            offset = created.alloc(byte_len).not_nil!
          end
          begin
            slab.buffer.bind(target) do |_, bound|
              ptr = LibGL.map_buffer_range(bound, LibGL::IntPtr.new(offset), LibGL::IntPtr.new(byte_len),
                LibGL::MAP_WRITE_BIT | LibGL::MAP_UNSYNCHRONIZED_BIT)
              if ptr.null?
                scratch = upload_scratch_slice(byte_len)
                stream.source.open do |io|
                  io.read_fully(scratch)
                  raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
                end
                LibGL.buffer_sub_data(bound, LibGL::IntPtr.new(offset), LibGL::IntPtr.new(byte_len), scratch.to_unsafe.as(Void*))
                ::GL.keep_alive(scratch)
              else
                begin
                  mapped = Slice.new(ptr.as(UInt8*), byte_len)
                  stream.source.open do |io|
                    io.read_fully(mapped)
                    raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
                  end
                ensure
                  LibGL.unmap_buffer(bound)
                end
              end
            end
            check_error
            slice = BufferSlice.new(slab.buffer, offset, byte_len, slab)
            cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, slice)
            cache_stream(stream)
            return slice
          rescue error
            slab.free(offset, byte_len)
            raise error
          end
        end
      {% end %}
      name = nil.as(::GL::Buffer?)
      begin
        name = ::GL::Buffer.new
        if IO::ByteFormat::SystemEndian == IO::ByteFormat::LittleEndian && byte_len > 0
          scratch = upload_scratch_slice(byte_len)
          stream.source.open do |io|
            io.read_fully(scratch)
            raise IO::Error.new("Excess scalar stream content") unless io.read_byte.nil?
          end
          name.upload_bytes(scratch, target: target)
        else
          data = stream.to_a
          name.upload(data, target: target)
        end
        check_error
        slice = BufferSlice.new(name)
        cache[key] = CacheEntry(Graphics::Stream(T)).new(stream, slice)
        cache_stream(stream)
        slice
      rescue error
        name.try(&.delete)
        raise error
      end
    end

    private def upload_scratch_slice(byte_len : Int32) : Bytes
      if byte_len <= @upload_scratch.size
        @upload_scratch[0, byte_len]
      elsif byte_len <= 4 * 1024 * 1024
        @upload_scratch = Bytes.new(byte_len)
      else
        Bytes.new(byte_len)
      end
    end

    private def flush_deferred_slab_frees : Nil
      unless @slab_free_ring_2.empty?
        @slab_free_ring_2.each(&.release)
        @slab_free_ring_2.clear
      end
      unless @slab_free_ring_1.empty?
        @slab_free_ring_1.each(&.release)
        @slab_free_ring_1.clear
      end
      unless @deferred_slab_frees.empty?
        @deferred_slab_frees.each(&.release)
        @deferred_slab_frees.clear
      end
    end

    # Ages slab sub-allocations across two completed presents before returning
    # their byte ranges to the slab allocator, so unsynchronized map uploads
    # never overwrite ranges the GPU is still reading without calling glFinish.
    private def advance_deferred_slab_frees : Nil
      unless @slab_free_ring_2.empty?
        @slab_free_ring_2.each(&.release)
        @slab_free_ring_2.clear
      end
      recycled = @slab_free_ring_2
      @slab_free_ring_2 = @slab_free_ring_1
      @slab_free_ring_1 = @deferred_slab_frees
      @deferred_slab_frees = recycled
    end

    private def trim_buffer_slabs(slabs : Array(BufferSlab)) : Nil
      kept_empty = false
      slabs.reject! do |slab|
        if slab.empty?
          if kept_empty
            slab.delete
            true
          else
            kept_empty = true
            false
          end
        else
          false
        end
      end
    end

    private def delete_buffer_slabs(slabs : Array(BufferSlab)) : Nil
      slabs.each(&.delete)
      slabs.clear
    end

    private def prepare_source(source : Graphics::NativeTextureSource, resource) : NativeTexture
      raise Graphics::IncompatibleDevice.new("No native texture import path for this source")
    end

    # Allocates (once, cached like decoded textures) and refreshes the GPU
    # copy of a `Graphics::StreamingTexture`.
    private def prepare_source(source : Graphics::StreamingSource, resource) : NativeTexture
      key = Graphics.cache_key(resource)
      entry = @textures[key]?
      native = if entry && entry.source.value.try(&.same?(resource))
                 entry.native
               else
                 created = allocate_dynamic(resource.info, resource.mip_levels)
                 @textures[key] = TextureEntry.new(resource, created)
                 created
               end
      cache_texture(resource)
      info = native.info
      revision = native.stream_revision
      {% if flag?(:darwin) && !flag?(:ios) %}
        if source.stream.has_iosurface?
          native.stream_revision = source.stream.iosurface_since(revision) do |io_surface, plane|
            upload_iosurface(native, io_surface, plane)
          end
          generate_mipmaps(native) unless native.stream_revision == revision
          return native
        end
      {% end %}
      # Only the rectangles published since this copy (or the whole frame).
      native.stream_revision = source.stream.upload_since(revision) do |pixels, rect|
        upload = Graphics::PixelUpload.region(info, pixels, rect)
        upload_pixels(native, upload, upload.pixels, rect.x, rect.y, rect.width, rect.height)
      end
      # Each new revision regenerates the chain from its level 0.
      generate_mipmaps(native) unless native.stream_revision == revision
      native
    end

    {% if flag?(:darwin) && !flag?(:ios) %}
      @iosurface_rect_tex : UInt32 = 0_u32
      @iosurface_read_fbo : UInt32 = 0_u32
      @iosurface_draw_fbo : UInt32 = 0_u32

      # Zero-copy macOS IOSurface -> GL_TEXTURE_2D blit (0 CPU bytes copied).
      private def upload_iosurface(native : NativeTexture, io_surface : Pointer(Void), plane : Int32) : Nil
        ctx = LibMacIOSurfaceGL.cgl_get_current_context
        return if ctx.null?

        if @iosurface_rect_tex == 0_u32
          tex = 0_u32
          LibGL.gen_textures(1, pointerof(tex))
          @iosurface_rect_tex = tex
          rfbo = 0_u32
          dfbo = 0_u32
          LibGL.gen_framebuffers(1, pointerof(rfbo))
          LibGL.gen_framebuffers(1, pointerof(dfbo))
          @iosurface_read_fbo = rfbo
          @iosurface_draw_fbo = dfbo
        end

        w = native.info.width
        h = native.info.height
        internal_fmt, gl_fmt = case native.info.format
                               when Graphics::ColorFormat::R8  then {0x8229_u32, 0x1903_u32} # GL_R8, GL_RED
                               when Graphics::ColorFormat::RG8 then {0x822B_u32, 0x8227_u32} # GL_RG8, GL_RG
                               else                                 {LibGL::RGBA8, LibGL::RGBA}
                               end

        gl_tex_rect = 0x84F5_u32 # GL_TEXTURE_RECTANGLE
        LibGL.bind_texture(gl_tex_rect, @iosurface_rect_tex)
        err = LibMacIOSurfaceGL.cgl_tex_image_iosurface_2d(
          ctx, gl_tex_rect, internal_fmt, w, h, gl_fmt, LibGL::UNSIGNED_BYTE, io_surface, plane.to_u32
        )
        if err == 0
          LibGL.bind_framebuffer(0x8CA8_u32, @iosurface_read_fbo) # GL_READ_FRAMEBUFFER
          LibGL.framebuffer_texture_2d(0x8CA8_u32, LibGL::COLOR_ATTACHMENT0, gl_tex_rect, @iosurface_rect_tex, 0)
          LibGL.bind_framebuffer(0x8CA9_u32, @iosurface_draw_fbo) # GL_DRAW_FRAMEBUFFER
          LibGL.framebuffer_texture_2d(0x8CA9_u32, LibGL::COLOR_ATTACHMENT0, LibGL::TEXTURE_2D, native.handle.to_unsafe, 0)
          LibGL.blit_framebuffer(0, 0, w, h, 0, 0, w, h, LibGL::COLOR_BUFFER_BIT, LibGL::NEAREST)
          LibGL.bind_framebuffer(LibGL::FRAMEBUFFER, 0_u32)
        end
        LibGL.bind_texture(gl_tex_rect, 0_u32)
      end
    {% end %}

    private def prepare_source(source : TextureSource, resource) : NativeTexture
      check_native(source.native)
      raise ArgumentError.new("Native texture metadata mismatch") unless source.native.info == resource.info
      source.native
    end

    private def prepare_source(source : Content::Source, resource) : NativeTexture
      return prepare_levels(resource) if resource.layout
      decoder = resource.decoder || raise ArgumentError.new("Byte content requires an image decoder")
      image = source.open { |io| decoder.decode(io) }
      info = Graphics::ImageInfo.new(image.width, image.height, image.row_stride, image.color_space, image.alpha_mode)
      raise Content::ChangedSource.new("Decoded image metadata changed") unless info == resource.info
      raise ArgumentError.new("Image exceeds device texture limit") if image.width > @max_texture_size || image.height > @max_texture_size
      name = nil.as(::GL::Texture?)
      begin
        row = image.width * 4
        bytes = image.bytes
        if row != image.row_stride
          packed = Bytes.new(row * image.height)
          image.height.times { |y| packed[y * row, row].copy_from(bytes[y * image.row_stride, row]) }
          bytes = packed
        end
        name = ::GL::Texture.new
        name.rgba8(image.width, image.height, bytes, image.color_space.srgb?)
        check_error
        # Client-memory tex_image_2d consumes the pointer before returning.
        # The descriptor and cache retain neither image nor staging bytes.
        native = track(name, info, levels: resource.mip_levels)
        generate_mipmaps(native)
        native
      rescue error
        name.try(&.delete)
        raise error
      end
    end

    # Uploads a precomputed texture's stored levels (block-compressed or
    # half-float), decoding them to RGBA8 first when the context lacks the
    # format.
    private def prepare_levels(resource : Graphics::TextureResource) : NativeTexture
      data = Graphics.upload_data(resource) { |format| supports?(format) }
      if data.width > @max_texture_size || data.height > @max_texture_size
        raise ArgumentError.new("Image exceeds device texture limit")
      end
      name = ::GL::Texture.new
      begin
        format = internal_format(data.format, resource.info.color_space.srgb?)
        name.bind(::GL::Texture::Target::Texture2D) do
          @context.pixel_storei(LibGL::UNPACK_ALIGNMENT, 1)
          @context.pixel_storei(LibGL::UNPACK_ROW_LENGTH, 0)
          data.levels.each_with_index do |level, index|
            upload_level(data.format, format, index, data.level_width(index), data.level_height(index), level)
          end
        end
        check_error
        track(name, resource.info, levels: data.levels.size)
      rescue error
        name.delete
        raise error
      end
    end

    private def upload_level(format : Graphics::TextureFormat, internal : UInt32, level : Int32, width : Int32, height : Int32, bytes : Bytes) : Nil
      pointer = bytes.to_unsafe.as(Void*)
      if format.compressed?
        LibGL.compressed_tex_image_2d(LibGL::TEXTURE_2D, level, internal, width, height, 0, bytes.size, pointer)
      else
        type = format.hdr? ? LibGL::HALF_FLOAT : LibGL::UNSIGNED_BYTE
        LibGL.tex_image_2d(LibGL::TEXTURE_2D, level, internal.to_i32, width, height, 0, LibGL::RGBA, type, pointer)
      end
    end

    private def check_native(native : NativeTexture)
      check
      unless native.device.same?(@device) && !native.device.closed?
        raise Graphics::IncompatibleDevice.new("Texture belongs to another or closed device")
      end
    end

    private def track(name : ::GL::Texture, info : Graphics::ImageInfo, bottom_up = false, *, levels = 1) : NativeTexture
      native = NativeTexture.new(@device, name, info, bottom_up, levels)
      if levels > 1
        name.bind(::GL::Texture::Target::Texture2D) do |_, target|
          target.tex_parameteri(LibGL::TEXTURE_BASE_LEVEL, 0)
          target.tex_parameteri(LibGL::TEXTURE_MAX_LEVEL, levels - 1)
        end
      end

      native
    end

    private def collect_streams(cache, kind : UInt8)
      cache.reject! do |key, entry|
        dead = entry.source.value.nil?
        resource_residency.remove({kind, key}) if dead
        entry.handle.release if dead
        dead
      end
    end

    private def collect_streams_deferred(cache, kind : UInt8)
      cache.reject! do |key, entry|
        dead = entry.source.value.nil?
        if dead
          resource_residency.remove({kind, key})
          discard_cached_buffer(entry.handle)
        end
        dead
      end
    end

    private def delete_streams(cache)
      cache.each_value do |entry|
        entry.handle.buffer.delete if entry.handle.slab.nil?
      end
      cache.clear
    end
  end
end
