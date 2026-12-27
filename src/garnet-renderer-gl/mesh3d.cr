module Garnet::OpenGL
  class Renderer
    @program_3d : ::GL::Program?
    @map_samplers_3d = {} of Graphics::Sampler3D => ::GL::Sampler
    @material_programs_3d = {} of Tuple(Graphics::Vertex3D?, Graphics::Fragment3D?) => ::GL::Program
    @vao_3d : ::GL::VertexArray?
    @depth_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    @scene_depth_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    @edge_program_3d : ::GL::Program?
    @edge_vao_3d : ::GL::VertexArray?
    @ssao_program_3d : ::GL::Program?
    @ssao_blur_program_3d : ::GL::Program?
    @ssao_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    # Multisampled color and depth renderbuffers by extent, sample count and format.
    @msaa_3d = {} of Tuple(Int32, Int32, Int32, Graphics::ColorFormat) => Tuple(UInt32, UInt32)
    @max_samples_3d : Int32? = nil
    @uniform_buffer_3d : ::GL::Buffer?
    @screen_uniforms_3d : ::GL::Buffer?
    @uniforms_3d = Graphics::Mesh3DUniforms.new
    @uniform_bytes_3d = IO::Memory.new
    # Each batch's Draw3D block and parameter block offsets in `@uniform_buffer_3d`,
    # indexed in exact `draws` order to avoid per-draw hash lookups.
    @uniform_offsets_3d = [] of Tuple(Int32, Int32?)
    @uniform_alignment_3d = 0

    @batch_pool = Graphics::DrawBatch3D::Pool.new
    @fbo_3d_pool = [] of ::GL::Framebuffer
    @shadow_draws_3d = [] of Graphics::Draw3D
    @phase_first_3d = [] of Tuple(Graphics::DrawBatch3D, Int32)
    @phase_last_3d = [] of Tuple(Graphics::DrawBatch3D, Int32)
    EMPTY_PHASE_3D = [] of Tuple(Graphics::DrawBatch3D, Int32)
    # Persistent primary shadow atlas + per-cascade fingerprints so unchanged
    # shadow cascades skip redundant depth rendering without visual change.
    @shadow_atlas_cache_3d : Tuple(Int32, Int32, Graphics::Texture, ::GL::Framebuffer, ::GL::Texture)? = nil
    @shadow_slot_keys_3d = [] of Tuple(Garnet::Math::Mat4, Int32, UInt64)
    @shadow_atlas_busy_3d = false

    private def acquire_fbo_3d : ::GL::Framebuffer
      @fbo_3d_pool.pop? || ::GL::Framebuffer.new
    end

    private def release_fbo_3d(fbo : ::GL::Framebuffer) : Nil
      if @fbo_3d_pool.size < 8
        @fbo_3d_pool << fbo
      else
        fbo.delete
      end
    end

    private def supports_transient_3d? : Bool
      true
    end

    private def clear_shadow_atlas_cache_3d : Nil
      if cached = @shadow_atlas_cache_3d
        _, _, tex, fbo, depth = cached
        fbo.delete
        depth.delete
        if source = tex.resource.source.as?(TextureSource)
          release_fbo_for_texture_2d(source.native.handle.to_unsafe)
          source.native.handle.delete
        end
        @shadow_atlas_cache_3d = nil
      end
      @shadow_slot_keys_3d.clear
    end

    protected def with_shadow_atlas_scope(&)
      prev = @shadow_atlas_busy_3d
      begin
        yield
      ensure
        @shadow_atlas_busy_3d = prev
      end
    end

    private def shadow_casters_hash_3d(draws : Array(Graphics::Draw3D)) : UInt64
      h = 14695981039346656037_u64
      draws.each do |draw|
        mesh = draw.mesh
        mat = draw.material
        h = (h ^ mesh.positions.object_id) &* 1099511628211_u64
        h = (h ^ mesh.indices.object_id) &* 1099511628211_u64
        h = (h ^ (mat.double_sided? ? 1_u64 : 0_u64)) &* 1099511628211_u64
        if mat.alpha.cutout?
          h = (h ^ (mat.texture.try(&.resource.object_id) || 0_u64)) &* 1099511628211_u64
          h = (h ^ mat.cutoff.unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        end
        if skin = draw.skin
          h = (h ^ skin.object_id) &* 1099511628211_u64
        end
        m = draw.transform
        # Hash the 12 affine elements (row-major 3x4) of the model transform.
        h = (h ^ m[0, 0].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[0, 1].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[0, 2].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[0, 3].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[1, 0].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[1, 1].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[1, 2].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[1, 3].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[2, 0].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[2, 1].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[2, 2].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
        h = (h ^ m[2, 3].unsafe_as(UInt32).to_u64) &* 1099511628211_u64
      end
      h
    end

    private def render_shadow_atlas_direct_3d(shadow : Graphics::Shadow3D, tile : Graphics::RenderTarget,
                                              cols : Int32, rows : Int32) : Graphics::Texture?
      check
      atlas_w = cols * tile.width
      atlas_h = rows * tile.height
      maximum = {@max_texture_size, @max_renderbuffer_size}.min
      return if atlas_w > maximum || atlas_h > maximum

      render_scope do
        atlas_target = Graphics::RenderTarget.new(atlas_w, atlas_h)
        use_cache = !@shadow_atlas_busy_3d
        if use_cache
          @shadow_atlas_busy_3d = true
          cached = @shadow_atlas_cache_3d
          if cached.nil? || cached[0] != atlas_w || cached[1] != atlas_h
            clear_shadow_atlas_cache_3d
            tex = ::GL::Texture.new
            tex.rgba8(atlas_w, atlas_h)
            info = Graphics::ImageInfo.new(atlas_w, atlas_h, color_space: Graphics::ColorSpace::Linear,
              alpha_mode: Graphics::AlphaMode::Premultiplied, format: atlas_target.format)
            atlas_tex = texture(track(tex, info, bottom_up: true))
            fbo = ::GL::Framebuffer.new
            depth = ::GL::Texture.new
            depth.bind(::GL::Texture::Target::Texture2D) do
              LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, LibGL::DEPTH_COMPONENT24.to_i32, atlas_w, atlas_h, 0,
                LibGL::DEPTH_COMPONENT, LibGL::UNSIGNED_INT, Pointer(Void).null)
              depth.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
              depth.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
            end
            fbo.attach(tex)
            ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0)
            raise Graphics::BackendError.new("Incomplete 3D shadow atlas framebuffer") if CHECK_ERRORS && !fbo.complete?
            ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
            cached = {atlas_w, atlas_h, atlas_tex, fbo, depth}
            @shadow_atlas_cache_3d = cached
          end
          _, _, atlas_tex, framebuffer, atlas_depth = cached
        else
          atlas_tex = transient_targets.acquire(atlas_target) do
            tex = ::GL::Texture.new
            tex.rgba8(atlas_w, atlas_h)
            info = Graphics::ImageInfo.new(atlas_w, atlas_h, color_space: Graphics::ColorSpace::Linear,
              alpha_mode: Graphics::AlphaMode::Premultiplied, format: atlas_target.format)
            texture(track(tex, info, bottom_up: true))
          end
          output = prepare(atlas_tex).handle
          framebuffer = acquire_fbo_3d
          atlas_depth = depth_3d(atlas_target)
          framebuffer.attach(output)
          ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, atlas_depth, 0)
          raise Graphics::BackendError.new("Incomplete 3D shadow atlas framebuffer") if CHECK_ERRORS && !framebuffer.complete?
        end

        white = prepare(Graphics::Drawing.white)
        fbo_bound = !use_cache
        begin
          gpu_scope("shadow") do
            slot = 0
            shadow.each_face_projection do |projection|
              col = slot % cols
              row = slot // cols
              vx = col * tile.width
              vy = (rows - 1 - row) * tile.height
              shadow.filter_casters_into(projection, @shadow_draws_3d)
              if use_cache
                slot_key = {projection, @shadow_draws_3d.size, shadow_casters_hash_3d(@shadow_draws_3d)}
                if slot < @shadow_slot_keys_3d.size && @shadow_slot_keys_3d[slot] == slot_key
                  slot += 1
                  next
                end
                if slot < @shadow_slot_keys_3d.size
                  @shadow_slot_keys_3d[slot] = slot_key
                else
                  while @shadow_slot_keys_3d.size < slot
                    @shadow_slot_keys_3d << {Garnet::Math::Mat4.identity, -1, 0_u64}
                  end
                  @shadow_slot_keys_3d << slot_key
                end
              end
              unless fbo_bound
                ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).bind_framebuffer(framebuffer)
                fbo_bound = true
              end
              face = Graphics::Frame3D.adopt(@shadow_draws_3d, projection, tile, Garnet::Color::WHITE, output: Graphics::Output3D::Depth)
              profile_3d_pass(face) do
                draws = Graphics::DrawBatch3D.collect(resolve_draws_3d(face), @batch_pool, depth_only: true)
                paint_3d(face, draws, white, white, white, white, white, white, EMPTY_SHADOW_FIELDS, EMPTY_CASCADES, atlas_depth, framebuffer,
                  false, subpass_timing: false, viewport: {vx, vy, tile.width, tile.height})
              end
              slot += 1
            end
          end
          @shadow_draws_3d.clear
          check_error if fbo_bound
          atlas_tex
        ensure
          @shadow_draws_3d.clear
          @context.disable(LibGL::SCISSOR_TEST) if fbo_bound
          ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind if fbo_bound
          release_fbo_3d(framebuffer) unless use_cache
        end
      end
    end

    private def render_shadow_atlas_3d(faces : Array(Graphics::Frame3D), tile : Graphics::RenderTarget,
                                       cols : Int32, rows : Int32) : Graphics::Texture?
      check
      atlas_w = cols * tile.width
      atlas_h = rows * tile.height
      maximum = {@max_texture_size, @max_renderbuffer_size}.min
      return if atlas_w > maximum || atlas_h > maximum

      render_scope do
        atlas_target = Graphics::RenderTarget.new(atlas_w, atlas_h)
        atlas_tex = transient_targets.acquire(atlas_target) do
          tex = ::GL::Texture.new
          tex.rgba8(atlas_w, atlas_h)
          info = Graphics::ImageInfo.new(atlas_w, atlas_h, color_space: Graphics::ColorSpace::Linear,
            alpha_mode: Graphics::AlphaMode::Premultiplied, format: atlas_target.format)
          texture(track(tex, info, bottom_up: true))
        end

        output = prepare(atlas_tex).handle
        framebuffer = acquire_fbo_3d
        white = prepare(Graphics::Drawing.white)
        atlas_depth = depth_3d(atlas_target)
        begin
          framebuffer.attach(output)
          framebuffer_target = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
          framebuffer_target.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, atlas_depth, 0)
          raise Graphics::BackendError.new("Incomplete 3D shadow atlas framebuffer") if CHECK_ERRORS && !framebuffer.complete?

          faces.each_with_index do |face, slot|
            col = slot % cols
            row = slot // cols
            vx = col * tile.width
            vy = (rows - 1 - row) * tile.height
            profile_3d_pass(face) do
              draws = Graphics::DrawBatch3D.collect(resolve_draws_3d(face), @batch_pool, depth_only: true)
              gpu_scope("shadow") do
                paint_3d(face, draws, white, white, white, white, white, white, EMPTY_SHADOW_FIELDS, EMPTY_CASCADES, atlas_depth, framebuffer,
                  false, subpass_timing: false, viewport: {vx, vy, tile.width, tile.height})
              end
            end
          end
          check_error
          atlas_tex
        ensure
          @context.disable(LibGL::SCISSOR_TEST)
          ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
          release_fbo_3d(framebuffer)
        end
      end
    end

    private def render_scene_3d(frame : Graphics::Frame3D) : Graphics::Texture
      frame_output(frame.target) { |destination| render_scene_3d_into(frame, destination) }
    end

    private def render_scene_3d_into(frame : Graphics::Frame3D, destination : Graphics::Texture?) : Graphics::Texture
      check
      render_scope do
        prev_shadow_busy = @shadow_atlas_busy_3d
        begin
          depth_only = frame.output.depth?
          if depth_only
            white = prepare(Graphics::Drawing.white)
            shadow = white
            specular = white
            refl_probe_tex = white
            probe_texture = white
            cluster_texture = white
            cluster_grid_tex = white
            bound, cascades = EMPTY_SHADOW_FIELDS, EMPTY_CASCADES
          else
            shadow_image, bound, cascades = shadow_inputs_3d(frame)
            shadow = prepare(shadow_image)
            refl_probe = frame.active_reflection_probe
            specular = prepare(frame.environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
            refl_probe_tex = prepare(refl_probe.try(&.environment) || Graphics::Drawing.white)
            probe_texture = prepare(frame.probe_volume.try(&.atlas_texture) || Graphics::Drawing.white)
            cluster_texture = prepare(frame.environment.extra_lights_texture || Graphics::Drawing.white)
            grid = frame.cluster_grid
            cluster_grid_tex = prepare(
              (frame.environment.extra_light_count > 0 && grid && grid.light_count > 0) ? grid.atlas_texture : Graphics::Drawing.white
            )
          end
          draws = Graphics::DrawBatch3D.collect(resolve_draws_3d(frame), @batch_pool, depth_only: depth_only)
          target = frame.target
          maximum = {@max_texture_size, @max_renderbuffer_size}.min
          raise ArgumentError.new("3D render target exceeds device limit") if target.width > maximum || target.height > maximum
          output = destination ? prepare(destination).handle : ::GL::Texture.new
          framebuffer = acquire_fbo_3d
          samples = msaa_samples_3d(frame)
          begin
            allocate_color_texture(output, target.width, target.height, target.format) unless destination
            if samples > 1
              attach_msaa_3d(framebuffer, target, samples)
            else
              framebuffer.attach(output)
              framebuffer_target = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
              framebuffer_target.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth_3d(target), 0)
            end
            raise Graphics::BackendError.new("Incomplete 3D graphics framebuffer") if CHECK_ERRORS && !framebuffer.complete?
            pass_name = Graphics::FrameProfiler.pass_name_for_3d(frame, @__pass_hint)
            if pass_name == "scene"
              paint_3d(frame, draws, shadow, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex,
                bound, cascades, depth_3d(target), framebuffer, samples > 1, subpass_timing: true)
              if samples > 1
                gpu_scope("scene.resolve", count_fragments: false) { resolve_color_3d(target, framebuffer, output) }
              end
            else
              gpu_scope(pass_name) do
                paint_3d(frame, draws, shadow, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex,
                  bound, cascades, depth_3d(target), framebuffer, samples > 1, subpass_timing: false)
                resolve_color_3d(target, framebuffer, output) if samples > 1
              end
            end
            check_error
            return destination if destination
            info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
              alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
            texture(track(output, info, bottom_up: true))
          rescue error
            output.delete unless destination
            raise error
          ensure
            ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).unbind
            release_fbo_3d(framebuffer)
          end
        ensure
          @shadow_atlas_busy_3d = prev_shadow_busy
        end
      end
    end

    # The sample count *frame* renders with: its `Graphics::Frame3D#msaa`,
    # lowered to the device's `GL_MAX_SAMPLES`.
    private def msaa_samples_3d(frame : Graphics::Frame3D) : Int32
      requested = frame.msaa
      return 1 if requested == 1
      limit = @max_samples_3d ||= @context.integer(LibGL::MAX_SAMPLES)
      Graphics::RenderTarget.supported_msaa(requested) { |count| count <= limit }
    end

    # Attaches multisampled color and depth renderbuffers for *target* to
    # *framebuffer*, binding it. `#resolve_color_3d` resolves the color.
    private def attach_msaa_3d(framebuffer : ::GL::Framebuffer, target : Graphics::RenderTarget, samples : Int32) : Nil
      color, depth = msaa_buffers_3d(target, samples)
      ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).bind_framebuffer(framebuffer)
      LibGL.framebuffer_renderbuffer(LibGL::FRAMEBUFFER, LibGL::COLOR_ATTACHMENT0, LibGL::RENDERBUFFER, color)
      LibGL.framebuffer_renderbuffer(LibGL::FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::RENDERBUFFER, depth)
    end

    private def msaa_buffers_3d(target : Graphics::RenderTarget, samples : Int32) : Tuple(UInt32, UInt32)
      key = {target.width, target.height, samples, target.format}
      if existing = @msaa_3d[key]?
        return existing
      end
      ids = StaticArray(UInt32, 2).new(0_u32)
      LibGL.gen_renderbuffers(2, ids.to_unsafe)
      begin
        color_format = color_renderbuffer_format(target.format)
        {color_format, LibGL::DEPTH_COMPONENT24}.each_with_index do |format, index|
          LibGL.bind_renderbuffer(LibGL::RENDERBUFFER, ids[index])
          LibGL.renderbuffer_storage_multisample(LibGL::RENDERBUFFER, samples, format, target.width, target.height)
        end
        LibGL.bind_renderbuffer(LibGL::RENDERBUFFER, 0_u32)
        check_error
      rescue error
        LibGL.delete_renderbuffers(2, ids.to_unsafe)
        raise error
      end
      # Bounded like the depth attachments when callers resize their targets.
      if @msaa_3d.size >= 6
        _, oldest = @msaa_3d.shift
        delete_renderbuffers_3d(oldest)
      end
      @msaa_3d[key] = {ids[0], ids[1]}
    end

    private def delete_renderbuffers_3d(buffers : Tuple(UInt32, UInt32)) : Nil
      ids = StaticArray[buffers[0], buffers[1]]
      LibGL.delete_renderbuffers(2, ids.to_unsafe)
    end

    # Resolves the multisampled color of *scene_fbo* into *output*.
    private def resolve_color_3d(target : Graphics::RenderTarget, scene_fbo : ::GL::Framebuffer, output : ::GL::Texture) : Nil
      blit_3d(target, scene_fbo, LibGL::COLOR_BUFFER_BIT) do |draw_target|
        draw_target.framebuffer_texture2_d(LibGL::COLOR_ATTACHMENT0, LibGL::TEXTURE_2D, output, 0)
      end
    end

    # Resolves the multisampled depth of *scene_fbo* into the single-sampled
    # *depth* texture that SSAO and edge lines read.
    private def resolve_depth_3d(target : Graphics::RenderTarget, scene_fbo : ::GL::Framebuffer, depth : ::GL::Texture) : Nil
      blit_3d(target, scene_fbo, LibGL::DEPTH_BUFFER_BIT) do |draw_target|
        draw_target.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0)
      end
    end

    # Blits *mask* from *scene_fbo* into a scratch framebuffer the block
    # attaches its destination to, then rebinds *scene_fbo*. Blitting from a
    # multisampled framebuffer resolves it.
    private def blit_3d(target : Graphics::RenderTarget, scene_fbo : ::GL::Framebuffer, mask : UInt32,
                        & : ::GL::FramebufferTarget ->) : Nil
      copy_fbo = acquire_fbo_3d
      begin
        read_target = ::GL::FramebufferTarget.new(LibGL::READ_FRAMEBUFFER)
        draw_target = ::GL::FramebufferTarget.new(LibGL::DRAW_FRAMEBUFFER)
        read_target.bind_framebuffer(scene_fbo)
        draw_target.bind_framebuffer(copy_fbo)
        yield draw_target
        @context.blit_framebuffer(0, 0, target.width, target.height, 0, 0, target.width, target.height,
          mask, LibGL::NEAREST)
        check_error
      ensure
        LibGL.framebuffer_texture_2d(LibGL::DRAW_FRAMEBUFFER, LibGL::COLOR_ATTACHMENT0, LibGL::TEXTURE_2D, 0_u32, 0)
        LibGL.framebuffer_texture_2d(LibGL::DRAW_FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, 0_u32, 0)
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).bind_framebuffer(scene_fbo)
        release_fbo_3d(copy_fbo)
      end
    end

    # A depth texture rather than a renderbuffer, so edge lines can read it.
    private def depth_3d(target : Graphics::RenderTarget) : ::GL::Texture
      extent = {target.width, target.height}
      if existing = @depth_3d[extent]?
        return existing
      end
      depth = ::GL::Texture.new
      begin
        depth.bind(::GL::Texture::Target::Texture2D) do
          LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, LibGL::DEPTH_COMPONENT24.to_i32, target.width, target.height, 0,
            LibGL::DEPTH_COMPONENT, LibGL::UNSIGNED_INT, Pointer(Void).null)
          depth.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
          depth.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
        end
        check_error
        # Keep the shadow, reflection, and color depth attachments across frames
        # without thrashing when a scene renders multiple 3D target sizes.
        @depth_3d.shift[1].delete if @depth_3d.size >= 8
        @depth_3d[extent] = depth
      rescue error
        depth.delete
        raise error
      end
      depth
    end

    # Paints *frame* into *scene_fbo*. With *multisampled*, the framebuffer
    # holds multisampled renderbuffers and *depth* receives a resolve of the
    # opaque depth for the passes that read it.
    private def paint_3d(frame, draws, shadow_texture, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex,
                         bound, cascades, depth, scene_fbo, multisampled = false, *, subpass_timing : Bool = false,
                         viewport : Tuple(Int32, Int32, Int32, Int32)? = nil)
      vao = @vao_3d ||= ::GL::VertexArray.new
      @context.disable(0x8DB9_u32) unless profile.gles?
      @context.enable(LibGL::MULTISAMPLE) if multisampled && !profile.gles?
      if vp = viewport
        @context.enable(LibGL::SCISSOR_TEST)
        @context.scissor(vp[0], vp[1], vp[2], vp[3])
        @context.viewport(vp[0], vp[1], vp[2], vp[3])
      else
        @context.disable(LibGL::SCISSOR_TEST)
        @context.viewport(0, 0, frame.target.width, frame.target.height)
      end
      @context.enable(LibGL::DEPTH_TEST)
      @context.depth_func(LibGL::LESS)
      @context.depth_mask(1_u8)
      @context.front_face(frame.flip_cull? ? LibGL::CW : LibGL::CCW)
      @context.cull_face(LibGL::BACK)
      clear = frame.clear
      @context.clear_color(clear.red * clear.alpha, clear.green * clear.alpha, clear.blue * clear.alpha, clear.alpha)
      if profile.gles?
        @context.clear_depthf(1_f32)
      else
        @context.clear_depth(1.0)
      end
      @context.clear(LibGL::COLOR_BUFFER_BIT | LibGL::DEPTH_BUFFER_BIT)
      @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
      vao.bind
      unless draws.empty?
        bind_optional_textures_3d
        bind_frame_textures_3d(shadow_texture, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex)
      end
      depth_only = frame.output.depth?
      if depth_only
        @context.active_texture(LibGL::TEXTURE0)
        shadow_texture.handle.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(0_u32, map_sampler_3d(Graphics::Sampler3D.new(filter: :nearest)))
      end
      # A vertex graph can read the eye and scene uniforms even in a depth pass.
      if depth_only && !draws.any?(&.draw.material.vertex)
        edges = nil
        ssao = nil
        needs_scene_depth = false
        @uniforms_3d.frame(view_projection: frame.view_projection, environment: EMPTY_ENV_3D,
          probe: EMPTY_PROBE_3D, spots: EMPTY_SPOTS_3D, bound_shadows: bound,
          cascade_shadows: cascades, scene_env: EMPTY_SCENE_ENV_3D,
          shadow_view: Garnet::Math::Mat4.identity,
          shadow: StaticArray[0_f32, 0_f32, frame.output.value.to_f32, 0_f32],
          clip_plane: frame.clip_plane_uniform, inverse_view_projection: Garnet::Math::Mat4.identity, shadow_bottom_up: false,
          debug_view: frame.debug_view)
      else
        environment = frame.environment.uniforms(frame.eye)
        environment[87] = 1_f32 if specular.bottom_up?
        edges = frame.edges if frame.output.color?
        ssao = frame.ssao if frame.output.color?
        needs_scene_depth = frame.output.color? && frame.debug_view.lit? && draws.any?(&.draw.material.reads_scene_depth?)
        inv_vp = needs_scene_depth ? frame.inverse_view_projection : (frame.view_projection.inverse? || Garnet::Math::Mat4.identity)
        shadow = frame.shadow
        @uniforms_3d.frame(view_projection: frame.view_projection, environment: environment,
          probe: frame.environment.diffuse_probe_uniforms, spots: frame.environment.spot_uniforms, bound_shadows: bound,
          cascade_shadows: cascades, scene_env: frame.environment.scene_uniforms,
          shadow_view: shadow.try(&.shader_transform) || Garnet::Math::Mat4.identity,
          shadow: StaticArray[shadow.try(&.bias) || 0_f32, shadow.try(&.strength) || 0_f32, frame.output.value.to_f32, shadow.try(&.shader_mode) || 0_f32],
          clip_plane: frame.clip_plane_uniform, inverse_view_projection: inv_vp, shadow_bottom_up: shadow_texture.bottom_up?,
          debug_view: frame.debug_view, previous_view_projection: frame.previous_view_projection,
          probe_volume: frame.probe_volume, probe_bottom_up: probe_texture.bottom_up?,
          extra_light_count: frame.environment.extra_light_count, extra_lights_bottom_up: cluster_texture.bottom_up?,
          reflection_probe: frame.active_reflection_probe, reflection_probe_bottom_up: refl_probe_tex.bottom_up?,
          cluster_grid: frame.cluster_grid, cluster_grid_bottom_up: cluster_grid_tex.bottom_up?)
      end
      stage_uniforms_3d(frame, draws, depth_only)
      current = nil
      reset_draw_state_3d
      begin_debug_view_3d(frame.debug_view)
      custom_fragments = frame.output.color? && frame.debug_view.lit?
      first, last = if edges || ssao || needs_scene_depth
                      @phase_first_3d.clear
                      @phase_last_3d.clear
                      draws.each_with_index do |batch, batch_idx|
                        if !batch.draw.material.alpha.translucent? && !batch.draw.material.outline?
                          @phase_first_3d << {batch, batch_idx}
                        else
                          @phase_last_3d << {batch, batch_idx}
                        end
                      end
                      {@phase_first_3d, @phase_last_3d}
                    else
                      @phase_first_3d.clear
                      draws.each_with_index { |batch, batch_idx| @phase_first_3d << {batch, batch_idx} }
                      {@phase_first_3d, EMPTY_PHASE_3D}
                    end
      {first, last}.each_with_index do |phase, index|
        if index == 1
          next unless edges || ssao || needs_scene_depth
          if multisampled && (ssao || edges)
            if subpass_timing
              gpu_scope("scene.depth_resolve", count_fragments: false) { resolve_depth_3d(frame.target, scene_fbo, depth) }
            else
              resolve_depth_3d(frame.target, scene_fbo, depth)
            end
          end
          if ssao
            if subpass_timing
              gpu_scope("ssao") { paint_ssao_3d(frame, ssao, depth, scene_fbo, !multisampled) }
            else
              paint_ssao_3d(frame, ssao, depth, scene_fbo, !multisampled)
            end
          end
          if edges
            if subpass_timing
              gpu_scope("edges") { paint_edges_3d(frame, edges, depth, !multisampled) }
            else
              paint_edges_3d(frame, edges, depth, !multisampled)
            end
          end
          if needs_scene_depth
            sd_tex = if subpass_timing
                       gpu_scope("scene.depth_copy", count_fragments: false) { snapshot_scene_depth_3d(frame.target, scene_fbo) }
                     else
                       snapshot_scene_depth_3d(frame.target, scene_fbo)
                     end
            unit = Graphics::Shaders::Mesh3D::BINDINGS["sceneDepthImage"].to_u32
            @context.active_texture(LibGL::TEXTURE0 + unit)
            sd_tex.bind(::GL::Texture::Target::Texture2D)
            @context.bind_sampler(unit, ::GL::Sampler.new(0_u32))
            @context.active_texture(LibGL::TEXTURE0)
          end
          # The passes above reuse texture units the mesh programs read.
          bind_frame_textures_3d(shadow_texture, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex)
          vao.bind
          current = nil
        end
        next if phase.empty?
        if subpass_timing
          scope_name = index == 0 ? "scene.opaque" : "scene.translucent"
          gpu_scope(scope_name) do
            phase.each do |(batch, batch_idx)|
              program = program_3d(custom_fragments ? batch.draw.material.program : nil,
                vertex: batch.draw.material.vertex)
              unless program.same?(current)
                program.use
                current = program
                reset_draw_state_3d
              end
              draw_3d(program, vao, batch, batch_idx, depth_only)
            end
          end
        else
          phase.each do |(batch, batch_idx)|
            program = program_3d(custom_fragments ? batch.draw.material.program : nil,
              vertex: batch.draw.material.vertex)
            unless program.same?(current)
              program.use
              current = program
              reset_draw_state_3d
            end
            draw_3d(program, vao, batch, batch_idx, depth_only)
          end
        end
      end
    ensure
      end_debug_view_3d(frame.debug_view)
      @context.active_texture(LibGL::TEXTURE0 + Graphics::Shaders::Mesh3D::BINDINGS["sceneDepthImage"].to_u32)
      LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
      @context.active_texture(LibGL::TEXTURE0)
      @context.front_face(LibGL::CCW)
      @context.depth_mask(1_u8)
      @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
      unless @map_samplers_3d.empty?
        empty = ::GL::Sampler.new(0_u32)
        Graphics::Shaders::Mesh3D::BINDINGS.each_value { |unit| @context.bind_sampler(unit.to_u32, empty) }
      end
      vao.try &.unbind
      ::GL::Program.unuse
    end

    # Whether `Frame3D#debug_view` currently overrides each batch's blend and
    # depth state (the Overdraw view).
    @debug_overdraw_3d = false

    # Sets the raster state *view* needs for the whole scene pass. Wireframe
    # draws triangle edges where the profile has polygon modes (desktop GL);
    # GLES and WebGL have none, so it renders solid there. Overdraw adds every
    # fragment, ignoring depth, so brighter pixels were shaded more often.
    private def begin_debug_view_3d(view : Graphics::DebugView3D) : Nil
      if view.wireframe?
        polygon_mode_3d(LibGL::LINE)
      elsif view.overdraw?
        @debug_overdraw_3d = true
        @context.disable(LibGL::DEPTH_TEST)
        @context.depth_mask(0_u8)
        @context.enable(LibGL::BLEND)
        @context.blend_func_separate(LibGL::ONE, LibGL::ONE, LibGL::ONE, LibGL::ONE)
      end
    end

    # Restores the state `#begin_debug_view_3d` changed.
    private def end_debug_view_3d(view : Graphics::DebugView3D) : Nil
      if view.wireframe?
        polygon_mode_3d(LibGL::FILL)
      elsif @debug_overdraw_3d
        @debug_overdraw_3d = false
        @context.enable(LibGL::DEPTH_TEST)
      end
    end

    private def polygon_mode_3d(mode : UInt32) : Nil
      {% unless flag?(:wasm32) %}
        @context.polygon_mode(LibGL::FRONT_AND_BACK, mode) unless profile.gles?
      {% end %}
    end

    # A mesh shader can declare samplers even when the draw does not use
    # them. Start each pass with complete textures, including when an unlit
    # UI surface draws first. Real maps and depth copies replace these later.
    private def bind_optional_textures_3d : Nil
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      white = prepare(Graphics::Drawing.white)
      nearest = map_sampler_3d(Graphics::Sampler3D.new(filter: :nearest))
      PHYSICAL_MAPS_3D.each { |name| bind_frame_unit_3d(bindings[name].to_u32, white, nearest) }
      bind_frame_unit_3d(LIGHTMAP_UNIT_3D, white, nearest)
      bind_frame_unit_3d(bindings["sceneDepthImage"].to_u32, white, nearest)
    end

    # Binds the shadow atlas, specular environment, reflection probe, SH9 probe
    # volume, Forward+ extra-light table, and cluster grid lookup every mesh program reads.
    private def bind_frame_textures_3d(shadow_texture, specular, refl_probe_tex, probe_texture, cluster_texture, cluster_grid_tex) : Nil
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      nearest = map_sampler_3d(Graphics::Sampler3D.new(filter: :nearest))
      repeat_u = map_sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat))
      bind_frame_unit_3d(bindings["shadowImage"].to_u32, shadow_texture, nearest)
      bind_frame_unit_3d(bindings["specularImage"].to_u32, specular, repeat_u)
      bind_frame_unit_3d(bindings["reflectionProbeImage"].to_u32, refl_probe_tex, repeat_u)
      bind_frame_unit_3d(bindings["probeVolumeImage"].to_u32, probe_texture, nearest)
      bind_frame_unit_3d(bindings["clusterDataImage"].to_u32, cluster_texture, nearest)
      bind_frame_unit_3d(bindings["clusterGridImage"].to_u32, cluster_grid_tex, nearest)
      @context.active_texture(LibGL::TEXTURE0)
    end

    private def bind_frame_unit_3d(unit : UInt32, texture, sampler : ::GL::Sampler) : Nil
      @context.active_texture(LibGL::TEXTURE0 + unit)
      texture.handle.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(unit, sampler)
    end

    EMPTY_ENV_3D       = Array(Float32).new(92, 0_f32)
    EMPTY_PROBE_3D     = Array(Float32).new(24, 0_f32)
    EMPTY_SPOTS_3D     = Array(Float32).new(32, 0_f32)
    EMPTY_SCENE_ENV_3D = Array(Float32).new(8, 0_f32)
    ZERO_MAP_FLAGS     = StaticArray[0_f32, 0_f32, 0_f32, 0_f32]
    ZERO_VEC4_3D       = StaticArray[0_f32, 0_f32, 0_f32, 0_f32]
    ZERO_PAD_3D        = Bytes.new(256, 0_u8)

    # Packs every batch's Draw3D block (and material parameters) into one
    # uniform buffer with a single upload, recording each batch's offsets.
    # Rewriting one block between draws would stall the driver on every draw.
    private def stage_uniforms_3d(frame, draws, depth_only : Bool = false) : Nil
      @uniform_offsets_3d.clear
      staged = @uniform_bytes_3d
      staged.clear
      target = frame.target
      draws.each do |batch|
        draw = batch.draw
        material = draw.material
        mesh = draw.mesh
        bytes = if depth_only && !material.vertex
                  stage_depth_uniform_bytes_3d(batch, mesh, material)
                else
                  resolved = prepare(material.texture || Graphics::Drawing.white)
                  flags = StaticArray(Float32, 4).new do |index|
                    material.physical_maps[index].try { |map| prepare(map.texture).bottom_up? ? -1_f32 : 1_f32 } || 0_f32
                  end
                  @uniforms_3d.draw(batch, uvs: !mesh.uvs.nil?, uv_sets: mesh.uv_set_count, normals: !mesh.normals.nil?, colors: !mesh.colors.nil?,
                    premultiplied: resolved.info.alpha_mode.premultiplied?, base_bottom_up: resolved.bottom_up?, map_flags: flags,
                    outline: StaticArray[frame.outline_pixels(material), 2_f32 / target.width, 2_f32 / target.height, material.outline_distance],
                    scene_depth_params: StaticArray[1_f32 / target.width, 1_f32 / target.height, material.soft_depth, 1_f32],
                    lightmap_bottom_up: material.lightmap.try { |lightmap| prepare(lightmap.texture).bottom_up? } || false,
                    tangents: !mesh.tangents.nil?)
                end
        offset = align_uniforms_3d(staged)
        staged.write(bytes)
        parameter_offset = if (material.vertex || (frame.output.color? && frame.debug_view.lit? && material.program)) && (values = material.parameters)
                             at = align_uniforms_3d(staged)
                             values.with_bytes { |parameters| staged.write(parameters) }
                             at
                           end
        @uniform_offsets_3d << {offset, parameter_offset}
      end
      return if staged.pos == 0
      buffer = @uniform_buffer_3d ||= ::GL::Buffer.new
      uniform = ::GL::Buffer::Target::Uniform
      uniform.bind_buffer(buffer)
      bytes = staged.to_slice
      # Orphan the previous storage so the upload never waits on the GPU.
      uniform.buffer_data(LibGL::IntPtr.new(bytes.size), bytes.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
    end

    private def stage_depth_uniform_bytes_3d(batch, mesh, material) : Bytes
      if material.alpha.cutout?
        resolved = prepare(material.texture || Graphics::Drawing.white)
        @uniforms_3d.draw(batch, uvs: !mesh.uvs.nil?, uv_sets: mesh.uv_set_count, normals: false, colors: !mesh.colors.nil?,
          premultiplied: resolved.info.alpha_mode.premultiplied?, base_bottom_up: resolved.bottom_up?, map_flags: ZERO_MAP_FLAGS,
          outline: ZERO_VEC4_3D, scene_depth_params: ZERO_VEC4_3D, lightmap_bottom_up: false)
      else
        @uniforms_3d.draw(batch, uvs: false, uv_sets: 0, normals: false, colors: false,
          premultiplied: false, base_bottom_up: false, map_flags: ZERO_MAP_FLAGS,
          outline: ZERO_VEC4_3D, scene_depth_params: ZERO_VEC4_3D, lightmap_bottom_up: false)
      end
    end

    private def align_uniforms_3d(io : IO::Memory) : Int32
      alignment = @uniform_alignment_3d
      if alignment == 0
        alignment = @uniform_alignment_3d = {@context.integer(LibGL::UNIFORM_BUFFER_OFFSET_ALIGNMENT), 16}.max
      end
      pad = (alignment - io.pos % alignment) % alignment
      if pad > 0
        if pad <= ZERO_PAD_3D.size
          io.write(ZERO_PAD_3D[0, pad])
        else
          pad.times { io.write_byte(0_u8) }
        end
      end
      io.pos.to_i32
    end

    # State last sent while painting one frame. Draw calls only resend what
    # changed: geometry bindings, material textures, blend and cull state.
    @state_mesh : Tuple(UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64)? = nil
    @state_index_offset = 0
    @state_attrib_mask : UInt16 = 0xFFFF_u16
    @state_material : Graphics::Material3D? = nil
    @state_blend : Tuple(Graphics::Alpha3D, Bool)? = nil
    @state_cull : Bool? = nil

    private def reset_draw_state_3d : Nil
      @state_mesh = nil
      @state_index_offset = 0
      @state_attrib_mask = 0xFFFF_u16
      @state_material = nil
      @state_blend = nil
      @state_cull = nil
    end

    private def disable_attribute_3d(location : UInt32) : Nil
      bit = 1_u16 << location
      if (@state_attrib_mask & bit) != 0
        @context.disable_vertex_attrib_array(location)
        @state_attrib_mask &= ~bit
      end
    end

    private def draw_3d(program, vao, batch, batch_idx : Int32, depth_only : Bool = false) : Nil
      draw = batch.draw
      mesh, material = draw.mesh, draw.material
      blend_state = {material.alpha.translucent? ? material.alpha : Graphics::Alpha3D::Opaque, material.depth_write?}
      unless @debug_overdraw_3d || @state_blend == blend_state
        case material.alpha
        when .additive?
          @context.enable(LibGL::BLEND)
          @context.blend_func_separate(LibGL::ONE, LibGL::ONE, LibGL::ZERO, LibGL::ONE)
        when .multiply?
          @context.enable(LibGL::BLEND)
          @context.blend_func_separate(LibGL::DST_COLOR, LibGL::ZERO, LibGL::ZERO, LibGL::ONE)
        when .blend?
          @context.enable(LibGL::BLEND)
          @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
        else
          @context.disable(LibGL::BLEND)
        end
        @context.depth_mask(material.depth_write? ? 1_u8 : 0_u8)
        @state_blend = blend_state
      end
      cull = !material.double_sided?
      unless @state_cull == cull
        cull ? @context.enable(LibGL::CULL_FACE) : @context.disable(LibGL::CULL_FACE)
        @state_cull = cull
      end
      # A custom vertex stage may sample displacement maps even when
      # the pass writes only depth. Keep its streams and bindings together.
      minimal = depth_only && !material.vertex
      bind_mesh_3d(vao, draw, mesh, material, minimal)
      offset, parameter_offset = @uniform_offsets_3d.unsafe_fetch(batch_idx)
      uniform = ::GL::Buffer::Target::Uniform
      buffer = @uniform_buffer_3d || raise Graphics::BackendError.new("3D uniforms were not staged")
      uniform.bind_buffer_range(DRAW_BINDING_3D, buffer, LibGL::IntPtr.new(offset), LibGL::IntPtr.new(Graphics::Shaders::Mesh3D::Draw3D::SIZE))
      if (start = parameter_offset) && (param_size = material.parameters.try(&.size))
        uniform.bind_buffer_range(PARAMETER_BINDING_3D, buffer, LibGL::IntPtr.new(start), LibGL::IntPtr.new(param_size)) if param_size > 0
      end
      morph_tex = prepare(mesh.morph_atlas_texture || Graphics::Drawing.white)
      @context.active_texture(LibGL::TEXTURE0 + MORPH_TARGETS_UNIT_3D)
      morph_tex.handle.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(MORPH_TARGETS_UNIT_3D, map_sampler_3d(Graphics::Sampler3D.new(filter: :nearest)))
      @context.active_texture(LibGL::TEXTURE0)
      bind_material_3d(material, minimal)
      @context.draw_elements_instanced(LibGL::TRIANGLES, mesh.indices.size, LibGL::UNSIGNED_INT, Pointer(Void).new(@state_index_offset.to_u64), batch.size)
    end

    private def bind_mesh_3d(vao, draw, mesh, material, depth_only : Bool) : Nil
      skin = draw.skin
      if depth_only && !material.alpha.cutout?
        key = {Graphics.cache_key(mesh.positions), 0_u64, 0_u64, 0_u64,
               Graphics.cache_key(mesh.indices), skin.try { |v| Graphics.cache_key(v.binding) } || 0_u64,
               0_u64, 0_u64, 0_u64, 0_u64}
        return if @state_mesh == key
        pos_slice = upload(mesh.positions, @floats)
        vao.attribute_buffer(0_u32, pos_slice.buffer, 3, LibGL::FLOAT, offset: pos_slice.offset)
        @state_attrib_mask |= 1_u16
        disable_attribute_3d(1_u32)
        disable_attribute_3d(2_u32)
        bind_attribute_3d(vao, 3_u32, skin.try(&.binding.joints), 4)
        bind_attribute_3d(vao, 4_u32, skin.try(&.binding.weights), 4)
        disable_attribute_3d(5_u32)
        3.times { |index| disable_attribute_3d(6_u32 + index) }
        disable_attribute_3d(9_u32)
      else
        key = {Graphics.cache_key(mesh.positions), mesh.uvs.try { |v| Graphics.cache_key(v) } || 0_u64,
               depth_only ? 0_u64 : (mesh.normals.try { |v| Graphics.cache_key(v) } || 0_u64),
               mesh.colors.try { |v| Graphics.cache_key(v) } || 0_u64,
               Graphics.cache_key(mesh.indices), skin.try { |v| Graphics.cache_key(v.binding) } || 0_u64,
               uv_set_key_3d(mesh, 1), uv_set_key_3d(mesh, 2), uv_set_key_3d(mesh, 3),
               depth_only ? 0_u64 : (mesh.tangents.try { |v| Graphics.cache_key(v) } || 0_u64)}
        return if @state_mesh == key
        pos_slice = upload(mesh.positions, @floats)
        vao.attribute_buffer(0_u32, pos_slice.buffer, 3, LibGL::FLOAT, offset: pos_slice.offset)
        @state_attrib_mask |= 1_u16
        bind_attribute_3d(vao, 1_u32, mesh.uvs, 2)
        bind_attribute_3d(vao, 2_u32, depth_only ? nil : mesh.normals, 3)
        bind_attribute_3d(vao, 3_u32, skin.try(&.binding.joints), 4)
        bind_attribute_3d(vao, 4_u32, skin.try(&.binding.weights), 4)
        bind_attribute_3d(vao, 5_u32, mesh.colors, 4)
        # UV sets 1-3 sit at locations 6-8; tangent sits at location 9.
        3.times { |index| bind_attribute_3d(vao, 6_u32 + index, mesh.uv_set(index + 1), 2) }
        bind_attribute_3d(vao, 9_u32, depth_only ? nil : mesh.tangents, 4)
      end
      idx_slice = upload(mesh.indices, @indices)
      # Upload unbinds the element buffer from the current VAO, even when
      # the new slice shares the previous mesh's slab. Reattach it on each
      # mesh change. Repeated draws of the same mesh still return above.
      vao.index_buffer = idx_slice.buffer
      @state_index_offset = idx_slice.offset
      @state_mesh = key
    end

    private def bind_material_3d(material, depth_only : Bool) : Nil
      return if depth_only && !material.alpha.cutout?
      return if @state_material == material
      resolved = prepare(material.texture || Graphics::Drawing.white)
      @context.active_texture(LibGL::TEXTURE0)
      resolved.handle.bind(::GL::Texture::Target::Texture2D)
      # A sampler object avoids rewriting texture parameters, which forces
      # drivers to revalidate the texture on every draw.
      @context.bind_sampler(0_u32, map_sampler_3d(material.sampler.for_levels(resolved.levels)))
      bind_physical_maps(material) unless depth_only
      @state_material = material
    end

    DRAW_BINDING_3D       = Graphics::Shaders::Mesh3D::BINDINGS["draw"].to_u32
    PARAMETER_BINDING_3D  = 9_u32
    PHYSICAL_MAPS_3D      = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}
    LIGHTMAP_UNIT_3D      = Graphics::Shaders::Mesh3D::BINDINGS["lightmapImage"].to_u32
    MORPH_TARGETS_UNIT_3D = Graphics::Shaders::Mesh3D::BINDINGS["morphTargetsImage"].to_u32

    private def bind_physical_maps(material) : Nil
      material.physical_maps.each_with_index do |map, index|
        next unless map
        unit = Graphics::Shaders::Mesh3D::BINDINGS[PHYSICAL_MAPS_3D[index]].to_u32
        @context.active_texture(LibGL::TEXTURE0 + unit)
        native = prepare(map.texture)
        native.handle.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(unit, map_sampler_3d(map.sampler.for_levels(native.levels)))
      end
      if lightmap = material.lightmap
        unit = LIGHTMAP_UNIT_3D
        @context.active_texture(LibGL::TEXTURE0 + unit)
        native = prepare(lightmap.texture)
        native.handle.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(unit, map_sampler_3d(lightmap.sampler.for_levels(native.levels)))
      end
    ensure
      @context.active_texture(LibGL::TEXTURE0)
    end

    private def map_sampler_3d(settings : Graphics::Sampler3D) : ::GL::Sampler
      @map_samplers_3d[settings] ||= begin
        object = ::GL::Sampler.new(@context)
        object.parameteri(LibGL::TEXTURE_MIN_FILTER, min_filter(settings.min, settings.mip))
        object.parameteri(LibGL::TEXTURE_MAG_FILTER, (settings.mag.nearest? ? LibGL::NEAREST : LibGL::LINEAR).to_i32)
        object.parameteri(LibGL::TEXTURE_WRAP_S, wrap_3d(settings.wrap_u))
        object.parameteri(LibGL::TEXTURE_WRAP_T, wrap_3d(settings.wrap_v))
        if settings.mipmapped?
          object.parameterf(LibGL::TEXTURE_MIN_LOD, settings.min_lod)
          object.parameterf(LibGL::TEXTURE_MAX_LOD, settings.max_lod)
          # OpenGL ES samplers have no LOD bias.
          object.parameterf(LibGL::TEXTURE_LOD_BIAS, settings.lod_bias) unless profile.gles? || settings.lod_bias == 0
        end
        object.parameterf(LibGL::TEXTURE_MAX_ANISOTROPY, anisotropy(settings.anisotropy)) if @max_anisotropy > 1_f32
        object
      end
    end

    private def uv_set_key_3d(mesh : Graphics::Mesh3D, index : Int32) : UInt64
      mesh.uv_set(index).try { |stream| Graphics.cache_key(stream) } || 0_u64
    end

    private def bind_attribute_3d(vao, location, stream, count) : Nil
      if stream
        slice = upload(stream, @floats)
        vao.attribute_buffer(location, slice.buffer, count, LibGL::FLOAT, offset: slice.offset)
        @state_attrib_mask |= (1_u16 << location)
      else
        disable_attribute_3d(location)
      end
    end

    private def wrap_3d(wrap : Graphics::Wrap3D) : Int32
      case wrap
      in .clamp?  then LibGL::CLAMP_TO_EDGE.to_i32
      in .repeat? then LibGL::REPEAT.to_i32
      in .mirror? then LibGL::MIRRORED_REPEAT.to_i32
      end
    end

    private def program_3d(custom : Graphics::Fragment3D?, *, vertex : Graphics::Vertex3D? = nil) : ::GL::Program
      if custom || vertex
        @material_programs_3d[{vertex, custom}] ||= begin
          frag_source = if custom
                          profile.gles? ? custom.essl : custom.glsl
                        else
                          entry = Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT
                          profile.gles? ? entry.essl : entry.glsl
                        end
          vert_source = vertex.try { |vert| profile.gles? ? vert.essl : vert.glsl }
          make_program_3d(frag_source, vert_source)
        end
      else
        entry = Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT
        @program_3d ||= make_program_3d(profile.gles? ? entry.essl : entry.glsl)
      end
    end

    # Links the shared (or custom) vertex stage with *fragment* and binds the names
    # `garnet shaders build` gives GLSL bindings to the same-numbered uniform
    # block bindings and texture units.
    private def make_program_3d(fragment_source : String, vertex_source : String? = nil) : ::GL::Program
      entry = Graphics::Shaders::Mesh3D::MESH3D_VERTEX
      vertex = ::GL::VertexShader.new(vertex_source || (profile.gles? ? entry.essl : entry.glsl))
      fragment = ::GL::FragmentShader.new(fragment_source)
      vertex.compile
      fragment.compile
      program = ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      {DRAW_BINDING_3D, PARAMETER_BINDING_3D}.each do |binding|
        index = program.get_uniform_block_index("garnet_block#{binding}".to_unsafe)
        program.uniform_block_binding(index, binding) unless index == UInt32::MAX
      end
      program.use
      Graphics::Shaders::Mesh3D::BINDINGS.each_value do |binding|
        location = program.uniform_location("garnet_sampler#{binding}")
        @context.uniform1i(location, binding) if location >= 0
      end
      ::GL::Program.unuse
      program
    ensure
      vertex.try &.delete
      fragment.try &.delete
    end

    private def scene_depth_3d(target : Graphics::RenderTarget) : ::GL::Texture
      extent = {target.width, target.height}
      if existing = @scene_depth_3d[extent]?
        return existing
      end
      depth = ::GL::Texture.new
      begin
        depth.bind(::GL::Texture::Target::Texture2D) do
          LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, LibGL::DEPTH_COMPONENT24.to_i32, target.width, target.height, 0,
            LibGL::DEPTH_COMPONENT, LibGL::UNSIGNED_INT, Pointer(Void).null)
          depth.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
          depth.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
        end
        check_error
        @scene_depth_3d.shift[1].delete if @scene_depth_3d.size >= 8
        @scene_depth_3d[extent] = depth
      rescue error
        depth.delete
        raise error
      end
      depth
    end

    # Copies the opaque depth attachment into a separate texture so blended
    # draws can sample scene depth without a framebuffer feedback loop. A
    # multisampled attachment resolves in the copy.
    private def snapshot_scene_depth_3d(target : Graphics::RenderTarget, scene_fbo : ::GL::Framebuffer) : ::GL::Texture
      copy = scene_depth_3d(target)
      resolve_depth_3d(target, scene_fbo, copy)
      copy
    end

    private def ssao_texture_3d(target : Graphics::RenderTarget) : ::GL::Texture
      extent = {target.width, target.height}
      if existing = @ssao_3d[extent]?
        return existing
      end
      tex = ::GL::Texture.new
      begin
        tex.rgba8(target.width, target.height)
        tex.bind(::GL::Texture::Target::Texture2D) do
          tex.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
          tex.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
        end
        check_error
        if @ssao_3d.size >= 4
          oldest = @ssao_3d.first_key
          @ssao_3d.delete(oldest).try &.delete
        end
        @ssao_3d[extent] = tex
      rescue error
        tex.delete
        raise error
      end
    end

    private alias SsaoShaders = Graphics::Shaders::Ssao3D
    private alias EdgeShaders = Graphics::Shaders::Edges3D

    # Computes raw horizon ambient occlusion into a scratch target, then
    # applies an edge-preserving bilateral blur blended onto the color buffer.
    # Uses texture units 0 and 2; `#paint_3d` rebinds the mesh textures afterwards.
    # With *attached*, *depth* is the scene's depth attachment, detached
    # while it is read; otherwise it is a resolved copy.
    private def paint_ssao_3d(frame, ssao : Graphics::SSAO3D, depth : ::GL::Texture, scene_fbo : ::GL::Framebuffer, attached = true) : Nil
      framebuffer = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
      LibGL.framebuffer_texture_2d(LibGL::FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, 0_u32, 0) if attached
      raw_program = @ssao_program_3d ||= screen_program_3d(SsaoShaders::SSAO_VERTEX, SsaoShaders::SSAO_FRAGMENT, SsaoShaders::BINDINGS)
      blur_program = @ssao_blur_program_3d ||= screen_program_3d(SsaoShaders::SSAO_VERTEX, SsaoShaders::SSAO_BLUR_FRAGMENT, SsaoShaders::BINDINGS)
      ao_tex = ssao_texture_3d(frame.target)
      ao_fbo = acquire_fbo_2d
      upload_screen_uniforms_3d(ssao.uniforms(frame.inverse_view_projection, frame.eye, frame.target.width, frame.target.height, 1_f32).bytes,
        SsaoShaders::BINDINGS["ssao"])
      begin
        # Raw GTAO into ao_tex.
        ao_fbo.attach(ao_tex)
        raise Graphics::BackendError.new("Incomplete SSAO framebuffer") if CHECK_ERRORS && !ao_fbo.complete?
        raw_program.use
        @context.disable(LibGL::DEPTH_TEST)
        @context.disable(LibGL::CULL_FACE)
        @context.depth_mask(0_u8)
        @context.disable(LibGL::BLEND)
        bind_screen_texture_3d(SsaoShaders::BINDINGS["depthImage"], depth)
        (@edge_vao_3d ||= ::GL::VertexArray.new).bind
        @context.draw_arrays(LibGL::TRIANGLES, 0, 3)

        # Bilateral edge-preserving blur blended onto the scene color.
        framebuffer.bind_framebuffer(scene_fbo)
        blur_program.use
        @context.enable(LibGL::BLEND)
        @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
        bind_screen_texture_3d(SsaoShaders::BINDINGS["aoImage"], ao_tex)
        @context.draw_arrays(LibGL::TRIANGLES, 0, 3)
      ensure
        release_fbo_2d(ao_fbo)
        framebuffer.bind_framebuffer(scene_fbo)
        unbind_screen_textures_3d(SsaoShaders::BINDINGS)
        framebuffer.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0) if attached
        @context.enable(LibGL::DEPTH_TEST)
        @context.depth_mask(1_u8)
        reset_draw_state_3d
      end
    end

    # Blends edge lines over the color attachment. With *attached*, the depth
    # texture is detached while it is read, then reattached for the draws
    # that follow; otherwise it is a resolved copy of multisampled depth.
    private def paint_edges_3d(frame, edges : Graphics::Edges3D, depth : ::GL::Texture, attached = true) : Nil
      framebuffer = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
      LibGL.framebuffer_texture_2d(LibGL::FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, 0_u32, 0) if attached
      program = @edge_program_3d ||= screen_program_3d(EdgeShaders::EDGES_VERTEX, EdgeShaders::EDGES_FRAGMENT, EdgeShaders::BINDINGS)
      block = edges.uniforms(frame.inverse_view_projection, frame.eye, frame.outline_scale, frame.target.width, frame.target.height, 1_f32)
      upload_screen_uniforms_3d(block.bytes, EdgeShaders::BINDINGS["edges"])
      program.use
      @context.disable(LibGL::DEPTH_TEST)
      @context.disable(LibGL::CULL_FACE)
      @context.depth_mask(0_u8)
      @context.enable(LibGL::BLEND)
      bind_screen_texture_3d(EdgeShaders::BINDINGS["depthImage"], depth)
      (@edge_vao_3d ||= ::GL::VertexArray.new).bind
      @context.draw_arrays(LibGL::TRIANGLES, 0, 3)
      unbind_screen_textures_3d(EdgeShaders::BINDINGS)
      framebuffer.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0) if attached
      @context.enable(LibGL::DEPTH_TEST)
      @context.depth_mask(1_u8)
      reset_draw_state_3d
    end

    # Links a full-screen pass from generated entries, binding each
    # `garnet_block<n>` to uniform binding n and each `garnet_sampler<n>` to
    # texture unit n.
    private def screen_program_3d(vertex_entry, fragment_entry, bindings : Hash(String, Int32)) : ::GL::Program
      vertex = ::GL::VertexShader.new(profile.gles? ? vertex_entry.essl : vertex_entry.glsl)
      fragment = ::GL::FragmentShader.new(profile.gles? ? fragment_entry.essl : fragment_entry.glsl)
      vertex.compile
      fragment.compile
      program = ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      program.use
      bindings.each_value do |binding|
        index = program.get_uniform_block_index("garnet_block#{binding}".to_unsafe)
        program.uniform_block_binding(index, binding.to_u32) unless index == UInt32::MAX
        location = program.uniform_location("garnet_sampler#{binding}")
        @context.uniform1i(location, binding) if location >= 0
      end
      ::GL::Program.unuse
      program
    ensure
      vertex.try &.delete
      fragment.try &.delete
    end

    # Uploads a full-screen pass's uniform block and binds it at *binding*.
    private def upload_screen_uniforms_3d(bytes : Bytes, binding : Int32) : Nil
      buffer = @screen_uniforms_3d ||= ::GL::Buffer.new
      uniform = ::GL::Buffer::Target::Uniform
      uniform.bind_buffer(buffer)
      uniform.buffer_data(LibGL::IntPtr.new(bytes.size), bytes.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
      uniform.bind_buffer_base(binding.to_u32, buffer)
    end

    private def bind_screen_texture_3d(unit : Int32, texture : ::GL::Texture) : Nil
      @context.active_texture(LibGL::TEXTURE0 + unit.to_u32)
      texture.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(unit.to_u32, ::GL::Sampler.new(0_u32))
    end

    private def unbind_screen_textures_3d(bindings : Hash(String, Int32)) : Nil
      bindings.each_value do |unit|
        @context.active_texture(LibGL::TEXTURE0 + unit.to_u32)
        LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
      end
      @context.active_texture(LibGL::TEXTURE0)
    end

    private def close_3d : Nil
      @edge_program_3d.try &.delete
      @edge_vao_3d.try &.delete
      @ssao_program_3d.try &.delete
      @ssao_blur_program_3d.try &.delete
      @screen_uniforms_3d.try &.delete
      @ssao_3d.each_value(&.delete)
      @ssao_3d.clear
      @depth_3d.each_value(&.delete)
      @depth_3d.clear
      @msaa_3d.each_value { |buffers| delete_renderbuffers_3d(buffers) }
      @msaa_3d.clear
      @scene_depth_3d.each_value(&.delete)
      @scene_depth_3d.clear
      if vao = @vao_3d
        vao.clear_buffers
        vao.delete
      end
      @program_3d.try &.delete
      @uniform_buffer_3d.try &.delete
      @material_programs_3d.each_value(&.delete)
      @material_programs_3d.clear
      @map_samplers_3d.each_value(&.delete)
      @map_samplers_3d.clear
      @fbo_3d_pool.each(&.delete)
      @fbo_3d_pool.clear
      clear_shadow_atlas_cache_3d
    end
  end
end
