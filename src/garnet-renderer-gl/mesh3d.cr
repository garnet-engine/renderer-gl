module Garnet::OpenGL
  class Renderer
    @program_3d : ::GL::Program?
    @map_samplers_3d = {} of Graphics::Sampler3D => ::GL::Sampler
    @material_programs_3d = {} of Graphics::Fragment3D => ::GL::Program
    @vao_3d : ::GL::VertexArray?
    @depth_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    @scene_depth_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    @edge_program_3d : ::GL::Program?
    @edge_vao_3d : ::GL::VertexArray?
    @ssao_program_3d : ::GL::Program?
    @ssao_blur_program_3d : ::GL::Program?
    @ssao_3d = {} of Tuple(Int32, Int32) => ::GL::Texture
    @uniform_buffer_3d : ::GL::Buffer?
    @uniforms_3d = Graphics::Mesh3DUniforms.new
    @uniform_bytes_3d = IO::Memory.new
    # Each batch's Draw3D block and parameter block offsets in `@uniform_buffer_3d`.
    @uniform_offsets_3d = Hash(Graphics::DrawBatch3D, Tuple(Int32, Int32?)).new.compare_by_identity
    @uniform_alignment_3d = 0

    # Edge lines (`Graphics::Edges3D`): a full-screen triangle that reads the
    # opaque draws' depth and blends ink over the color target.
    private EDGE_VERTEX_3D = <<-GLSL
      #version 330 core
      void main() {
        vec2 corner = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
        gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
      }
      GLSL

    private EDGE_FRAGMENT_3D = <<-GLSL
      #version 330 core
      uniform highp sampler2D depthImage;
      uniform mat4 inverseViewProjection;
      uniform vec4 edgeEye;
      uniform vec4 edgeSettings;
      uniform vec4 edgeColor;
      uniform vec2 pixelSize;
      out vec4 pixel;
      #{Graphics::EDGES_GLSL}
      float depthAt(vec2 q) {
        ivec2 extent = textureSize(depthImage, 0);
        return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
      }
      void main() {
        vec2 q = floor(gl_FragCoord.xy);
        vec2 x = vec2(1.0, 0.0);
        vec2 y = vec2(0.0, 1.0);
        float c = edgeSettings.x;
        float d = edgeSettings.y;
        vec4 crease = vec4(depthAt(q - x * c), depthAt(q + x * c), depthAt(q - y * c), depthAt(q + y * c));
        vec4 contour = vec4(depthAt(q - x * d), depthAt(q + x * d), depthAt(q - y * d), depthAt(q + y * d));
        float line = garnetEdgeLine(q, depthAt(q), crease, contour, inverseViewProjection, edgeEye, pixelSize, 1.0, edgeSettings);
        if (line <= 0.0) discard;
        pixel = edgeColor * line;
      }
      GLSL

    private SSAO_FRAGMENT_3D = <<-GLSL
      #version 330 core
      uniform highp sampler2D depthImage;
      uniform mat4 inverseViewProjection;
      uniform vec4 ssaoEye;
      uniform vec4 ssaoSettings;
      uniform vec2 pixelSize;
      out vec4 pixel;
      #{Graphics::SSAO_GLSL}
      float depthAt(vec2 q) {
        ivec2 extent = textureSize(depthImage, 0);
        return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
      }
      void main() {
        vec2 q = floor(gl_FragCoord.xy);
        float dC = depthAt(q);
        if (dC >= 1.0) {
          pixel = vec4(0.0, 0.0, 0.0, 1.0);
          return;
        }
        vec3 pos = garnetSsaoWorld(dC, q, inverseViewProjection, pixelSize, 1.0);
        vec4 dLRDU = vec4(depthAt(q + vec2(-1.0, 0.0)), depthAt(q + vec2(1.0, 0.0)),
                          depthAt(q + vec2(0.0, -1.0)), depthAt(q + vec2(0.0, 1.0)));
        vec3 normal = garnetSsaoNormal(q, dC, dLRDU, pos, ssaoEye.xyz, inverseViewProjection, pixelSize, 1.0);
        float pixelRadius = garnetSsaoPixelRadius(q, dC, pos, ssaoSettings.x, inverseViewProjection, pixelSize, 1.0);
        float noise = garnetSsaoNoise(q);
        int count = int(ssaoEye.w);
        float occSum = 0.0;
        for (int i = 0; i < 32; i++) {
          if (i >= count) break;
          float angle = (float(i) + noise) * (6.2831853 / float(count));
          vec2 dir = vec2(cos(angle), sin(angle));
          float maxOcc = 0.0;
          for (int s = 1; s <= 2; s++) {
            float stepPx = pixelRadius * (float(s) - 0.5 + 0.5 * fract(noise * 7.13 + float(i) * 0.37)) * 0.5;
            vec2 sq = q + dir * max(stepPx, 1.0);
            float sd = depthAt(sq);
            if (sd >= 1.0) continue;
            vec3 sp = garnetSsaoWorld(sd, sq, inverseViewProjection, pixelSize, 1.0);
            maxOcc = max(maxOcc, garnetSsaoTap(sp, pos, normal, ssaoSettings.x, ssaoSettings.z));
          }
          occSum += maxOcc;
        }
        float ao = clamp((occSum / float(count)) * 2.0 * ssaoSettings.y, 0.0, 1.0);
        if (ssaoSettings.w > 0.0) {
          ao *= 1.0 - smoothstep(0.6 * ssaoSettings.w, ssaoSettings.w, length(pos - ssaoEye.xyz));
        }
        pixel = vec4(ao, 0.0, 0.0, 1.0);
      }
      GLSL

    private SSAO_BLUR_FRAGMENT_3D = <<-GLSL
      #version 330 core
      uniform highp sampler2D depthImage;
      uniform sampler2D aoImage;
      uniform mat4 inverseViewProjection;
      uniform vec4 ssaoEye;
      uniform vec4 ssaoSettings;
      uniform vec2 pixelSize;
      out vec4 pixel;
      #{Graphics::SSAO_GLSL}
      float depthAt(vec2 q) {
        ivec2 extent = textureSize(depthImage, 0);
        return texelFetch(depthImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
      }
      float aoAt(vec2 q) {
        ivec2 extent = textureSize(aoImage, 0);
        return texelFetch(aoImage, clamp(ivec2(q), ivec2(0), extent - 1), 0).r;
      }
      void main() {
        vec2 q = floor(gl_FragCoord.xy);
        float dC = depthAt(q);
        if (dC >= 1.0) discard;
        vec3 pos = garnetSsaoWorld(dC, q, inverseViewProjection, pixelSize, 1.0);
        float centerDist = length(pos - ssaoEye.xyz);
        float depthSigma = max(ssaoSettings.x * 0.35, 0.05);
        float sum = 0.0;
        float total = 0.0;
        for (int dy = -2; dy <= 2; dy++) {
          for (int dx = -2; dx <= 2; dx++) {
            vec2 nq = q + vec2(float(dx), float(dy));
            float dn = depthAt(nq);
            if (dn >= 1.0) continue;
            vec3 pn = garnetSsaoWorld(dn, nq, inverseViewProjection, pixelSize, 1.0);
            float dd = abs(length(pn - ssaoEye.xyz) - centerDist) / depthSigma;
            float w = exp(-0.125 * float(dx * dx + dy * dy) - dd * dd);
            sum += aoAt(nq) * w;
            total += w;
          }
        }
        float occlusion = clamp(sum / max(total, 1e-5), 0.0, 1.0);
        if (occlusion <= 0.001) discard;
        pixel = vec4(0.0, 0.0, 0.0, occlusion);
      }
      GLSL

    @batch_pool = Graphics::DrawBatch3D::Pool.new

    private def supports_transient_3d? : Bool
      true
    end

    private def render_scene_3d(frame : Graphics::Frame3D) : Graphics::Texture
      frame_output(frame.target) { |destination| render_scene_3d_into(frame, destination) }
    end

    private def render_scene_3d_into(frame : Graphics::Frame3D, destination : Graphics::Texture?) : Graphics::Texture
      check
      render_scope do
        shadow_image, bound, cascades = shadow_inputs_3d(frame)
        shadow = prepare(shadow_image)
        specular = prepare(frame.environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
        draws = Graphics::DrawBatch3D.collect(resolve_draws_3d(frame), @batch_pool)
        target = frame.target
        maximum = {@max_texture_size, @max_renderbuffer_size}.min
        raise ArgumentError.new("3D render target exceeds device limit") if target.width > maximum || target.height > maximum
        output = destination ? prepare(destination).handle : ::GL::Texture.new
        framebuffer = ::GL::Framebuffer.new
        begin
          if !destination && target.format.hdr?
            output.bind(::GL::Texture::Target::Texture2D) do
              LibGL.tex_image_2d(LibGL::TEXTURE_2D, 0, LibGL::RGBA16F.to_i32, target.width, target.height, 0,
                LibGL::RGBA, LibGL::HALF_FLOAT, Pointer(Void).null)
            end
          elsif !destination
            output.rgba8(target.width, target.height)
          end
          framebuffer.attach(output)
          framebuffer_target = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
          framebuffer_target.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth_3d(target), 0)
          raise Graphics::BackendError.new("Incomplete 3D graphics framebuffer") if CHECK_ERRORS && !framebuffer.complete?
          paint_3d(frame, draws, shadow, specular, bound, cascades, depth_3d(target), framebuffer)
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
          framebuffer.delete
        end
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
        # Keep the shadow and color attachments across frames, with a bounded
        # footprint when a caller resizes its render targets.
        @depth_3d.shift[1].delete if @depth_3d.size == 2
        @depth_3d[extent] = depth
      rescue error
        depth.delete
        raise error
      end
      depth
    end

    private def paint_3d(frame, draws, shadow_texture, specular, bound, cascades, depth, scene_fbo)
      vao = @vao_3d ||= ::GL::VertexArray.new
      @context.disable(0x8DB9_u32) unless profile.gles?
      @context.disable(LibGL::SCISSOR_TEST)
      @context.enable(LibGL::DEPTH_TEST)
      @context.depth_func(LibGL::LESS)
      @context.depth_mask(1_u8)
      @context.front_face(frame.flip_cull? ? LibGL::CW : LibGL::CCW)
      @context.cull_face(LibGL::BACK)
      @context.viewport(0, 0, frame.target.width, frame.target.height)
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
      bind_frame_textures_3d(shadow_texture, specular)
      environment = frame.environment.uniforms(frame.eye)
      environment[87] = 1_f32 if specular.bottom_up?
      edges = frame.edges if frame.output.color?
      ssao = frame.ssao if frame.output.color?
      needs_scene_depth = frame.output.color? && draws.any?(&.draw.material.reads_scene_depth?)
      inv_vp = needs_scene_depth ? frame.inverse_view_projection : (frame.view_projection.inverse? || Garnet::Math::Mat4.identity)
      shadow = frame.shadow
      @uniforms_3d.frame(view_projection: frame.view_projection, environment: environment,
        probe: frame.environment.diffuse_probe_uniforms, spots: frame.environment.spot_uniforms, bound_shadows: bound,
        cascade_shadows: cascades, scene_env: frame.environment.scene_uniforms,
        shadow_view: shadow.try(&.shader_transform) || Garnet::Math::Mat4.identity,
        shadow: StaticArray[shadow.try(&.bias) || 0_f32, shadow.try(&.strength) || 0_f32, frame.output.value.to_f32, shadow.try(&.shader_mode) || 0_f32],
        clip_plane: frame.clip_plane_uniform, inverse_view_projection: inv_vp, shadow_bottom_up: shadow_texture.bottom_up?)
      stage_uniforms_3d(frame, draws)
      current = nil
      reset_draw_state_3d
      first, last = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(draws) : {draws, [] of Graphics::DrawBatch3D}
      {first, last}.each_with_index do |phase, index|
        if index == 1
          next unless edges || ssao || needs_scene_depth
          paint_ssao_3d(frame, ssao, depth, scene_fbo) if ssao
          paint_edges_3d(frame, edges, depth) if edges
          if needs_scene_depth
            sd_tex = snapshot_scene_depth_3d(frame.target, depth, scene_fbo)
            unit = Graphics::Shaders::Mesh3D::BINDINGS["sceneDepthImage"].to_u32
            @context.active_texture(LibGL::TEXTURE0 + unit)
            sd_tex.bind(::GL::Texture::Target::Texture2D)
            @context.bind_sampler(unit, ::GL::Sampler.new(0_u32))
            @context.active_texture(LibGL::TEXTURE0)
          end
          # The passes above reuse texture units the mesh programs read.
          bind_frame_textures_3d(shadow_texture, specular)
          vao.bind
          current = nil
        end
        phase.each do |batch|
          program = program_3d(frame.output.color? ? batch.draw.material.program : nil)
          unless program.same?(current)
            program.use
            current = program
            reset_draw_state_3d
          end
          draw_3d(program, vao, batch)
        end
      end
    ensure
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

    # Binds the shadow atlas and specular environment every mesh program reads.
    private def bind_frame_textures_3d(shadow_texture, specular) : Nil
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      shadow_unit = bindings["shadowImage"].to_u32
      @context.active_texture(LibGL::TEXTURE0 + shadow_unit)
      shadow_texture.handle.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(shadow_unit, map_sampler_3d(Graphics::Sampler3D.new(filter: :nearest)))
      specular_unit = bindings["specularImage"].to_u32
      @context.active_texture(LibGL::TEXTURE0 + specular_unit)
      specular.handle.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(specular_unit, map_sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat)))
      @context.active_texture(LibGL::TEXTURE0)
    end

    # Packs every batch's Draw3D block (and material parameters) into one
    # uniform buffer with a single upload, recording each batch's offsets.
    # Rewriting one block between draws would stall the driver on every draw.
    private def stage_uniforms_3d(frame, draws) : Nil
      @uniform_offsets_3d.clear
      staged = @uniform_bytes_3d
      staged.clear
      target = frame.target
      draws.each do |batch|
        draw = batch.draw
        material = draw.material
        mesh = draw.mesh
        resolved = prepare(material.texture || Graphics::Drawing.white)
        flags = StaticArray(Float32, 4).new do |index|
          material.physical_maps[index].try { |map| prepare(map.texture).bottom_up? ? -1_f32 : 1_f32 } || 0_f32
        end
        bytes = @uniforms_3d.draw(batch, uvs: !mesh.uvs.nil?, normals: !mesh.normals.nil?, colors: !mesh.colors.nil?,
          premultiplied: resolved.info.alpha_mode.premultiplied?, base_bottom_up: resolved.bottom_up?, map_flags: flags,
          outline: StaticArray[frame.outline_pixels(material), 2_f32 / target.width, 2_f32 / target.height, material.outline_distance],
          scene_depth_params: StaticArray[1_f32 / target.width, 1_f32 / target.height, material.soft_depth, 1_f32])
        offset = align_uniforms_3d(staged)
        staged.write(bytes)
        parameter_offset = if frame.output.color? && material.program && (values = material.parameters)
                             at = align_uniforms_3d(staged)
                             values.with_bytes { |parameters| staged.write(parameters) }
                             at
                           end
        @uniform_offsets_3d[batch] = {offset, parameter_offset}
      end
      return if staged.pos == 0
      buffer = @uniform_buffer_3d ||= ::GL::Buffer.new
      uniform = ::GL::Buffer::Target::Uniform
      uniform.bind_buffer(buffer)
      bytes = staged.to_slice
      # Orphan the previous storage so the upload never waits on the GPU.
      uniform.buffer_data(LibC::SSizeT.new(bytes.size), bytes.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
    end

    private def align_uniforms_3d(io : IO::Memory) : Int32
      alignment = @uniform_alignment_3d
      if alignment == 0
        alignment = @uniform_alignment_3d = {@context.integer(LibGL::UNIFORM_BUFFER_OFFSET_ALIGNMENT), 16}.max
      end
      ((alignment - io.pos % alignment) % alignment).times { io.write_byte(0_u8) }
      io.pos.to_i32
    end

    # State last sent while painting one frame. Draw calls only resend what
    # changed: geometry bindings, material textures, blend and cull state.
    @state_mesh : Tuple(UInt64, UInt64, UInt64, UInt64, UInt64, UInt64)? = nil
    @state_index_offset = 0
    @state_material : Graphics::Material3D? = nil
    @state_blend : Tuple(Graphics::Alpha3D, Bool)? = nil
    @state_cull : Bool? = nil

    private def reset_draw_state_3d : Nil
      @state_mesh = nil
      @state_index_offset = 0
      @state_material = nil
      @state_blend = nil
      @state_cull = nil
    end

    private def draw_3d(program, vao, batch) : Nil
      draw = batch.draw
      mesh, material = draw.mesh, draw.material
      blend_state = {material.alpha.translucent? ? material.alpha : Graphics::Alpha3D::Opaque, material.depth_write?}
      unless @state_blend == blend_state
        case material.alpha
        when .additive?
          @context.enable(LibGL::BLEND)
          @context.blend_func_separate(LibGL::ONE, LibGL::ONE, LibGL::ZERO, LibGL::ONE)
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
      skin = draw.skin
      key = {Graphics.cache_key(mesh.positions), mesh.uvs.try { |v| Graphics.cache_key(v) } || 0_u64,
             mesh.normals.try { |v| Graphics.cache_key(v) } || 0_u64, mesh.colors.try { |v| Graphics.cache_key(v) } || 0_u64,
             Graphics.cache_key(mesh.indices), skin.try { |v| Graphics.cache_key(v.binding) } || 0_u64}
      unless @state_mesh == key
        pos_slice = upload(mesh.positions, @floats)
        vao.attribute_buffer(0_u32, pos_slice.buffer, 3, LibGL::FLOAT, offset: pos_slice.offset)
        bind_attribute_3d(vao, 1_u32, mesh.uvs, 2)
        bind_attribute_3d(vao, 2_u32, mesh.normals, 3)
        bind_attribute_3d(vao, 3_u32, skin.try(&.binding.joints), 4)
        bind_attribute_3d(vao, 4_u32, skin.try(&.binding.weights), 4)
        bind_attribute_3d(vao, 5_u32, mesh.colors, 4)
        idx_slice = upload(mesh.indices, @indices)
        vao.index_buffer = idx_slice.buffer
        @state_index_offset = idx_slice.offset
        @state_mesh = key
      end
      offset, parameter_offset = @uniform_offsets_3d[batch]
      uniform = ::GL::Buffer::Target::Uniform
      buffer = @uniform_buffer_3d || raise Graphics::BackendError.new("3D uniforms were not staged")
      uniform.bind_buffer_range(DRAW_BINDING_3D, buffer, LibC::SSizeT.new(offset), LibC::SSizeT.new(Graphics::Shaders::Mesh3D::Draw3D::SIZE))
      if (start = parameter_offset) && (fragment = material.program)
        uniform.bind_buffer_range(PARAMETER_BINDING_3D, buffer, LibC::SSizeT.new(start), LibC::SSizeT.new(fragment.parameter_size))
      end
      unless @state_material == material
        resolved = prepare(material.texture || Graphics::Drawing.white)
        @context.active_texture(LibGL::TEXTURE0)
        resolved.handle.bind(::GL::Texture::Target::Texture2D)
        # A sampler object avoids rewriting texture parameters, which forces
        # drivers to revalidate the texture on every draw.
        @context.bind_sampler(0_u32, map_sampler_3d(material.sampler.for_levels(resolved.levels)))
        bind_physical_maps(material)
        @state_material = material
      end
      @context.draw_elements_instanced(LibGL::TRIANGLES, mesh.indices.size, LibGL::UNSIGNED_INT, Pointer(Void).new(@state_index_offset.to_u64), batch.size)
    end

    DRAW_BINDING_3D      = Graphics::Shaders::Mesh3D::BINDINGS["draw"].to_u32
    PARAMETER_BINDING_3D = 9_u32
    PHYSICAL_MAPS_3D     = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}

    private def bind_physical_maps(material) : Nil
      material.physical_maps.each_with_index do |map, index|
        next unless map
        unit = Graphics::Shaders::Mesh3D::BINDINGS[PHYSICAL_MAPS_3D[index]].to_u32
        @context.active_texture(LibGL::TEXTURE0 + unit)
        native = prepare(map.texture)
        native.handle.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(unit, map_sampler_3d(map.sampler.for_levels(native.levels)))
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

    private def bind_attribute_3d(vao, location, stream, count) : Nil
      if stream
        slice = upload(stream, @floats)
        vao.attribute_buffer(location, slice.buffer, count, LibGL::FLOAT, offset: slice.offset)
      else
        @context.disable_vertex_attrib_array(location)
      end
    end

    private def wrap_3d(wrap : Graphics::Wrap3D) : Int32
      case wrap
      in .clamp?  then LibGL::CLAMP_TO_EDGE.to_i32
      in .repeat? then LibGL::REPEAT.to_i32
      in .mirror? then LibGL::MIRRORED_REPEAT.to_i32
      end
    end

    private def program_3d(custom : Graphics::Fragment3D?) : ::GL::Program
      if custom
        @material_programs_3d[custom] ||= make_program_3d(profile.gles? ? custom.essl : custom.glsl)
      else
        entry = Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT
        @program_3d ||= make_program_3d(profile.gles? ? entry.essl : entry.glsl)
      end
    end

    # Links the shared vertex stage with *fragment* and binds the names
    # `garnet shaders build` gives GLSL bindings to the same-numbered uniform
    # block bindings and texture units.
    private def make_program_3d(fragment_source : String) : ::GL::Program
      entry = Graphics::Shaders::Mesh3D::MESH3D_VERTEX
      vertex = ::GL::VertexShader.new(profile.gles? ? entry.essl : entry.glsl)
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
        @scene_depth_3d.shift[1].delete if @scene_depth_3d.size >= 2
        @scene_depth_3d[extent] = depth
      rescue error
        depth.delete
        raise error
      end
      depth
    end

    # Copies the opaque depth attachment into a separate texture so blended
    # draws can sample scene depth without a framebuffer feedback loop.
    private def snapshot_scene_depth_3d(target : Graphics::RenderTarget, depth : ::GL::Texture,
                                        scene_fbo : ::GL::Framebuffer) : ::GL::Texture
      copy = scene_depth_3d(target)
      copy_fbo = ::GL::Framebuffer.new
      begin
        read_target = ::GL::FramebufferTarget.new(LibGL::READ_FRAMEBUFFER)
        draw_target = ::GL::FramebufferTarget.new(LibGL::DRAW_FRAMEBUFFER)
        read_target.bind_framebuffer(scene_fbo)
        draw_target.bind_framebuffer(copy_fbo)
        draw_target.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, copy, 0)
        @context.blit_framebuffer(0, 0, target.width, target.height, 0, 0, target.width, target.height,
          LibGL::DEPTH_BUFFER_BIT, LibGL::NEAREST)
        check_error
      ensure
        ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER).bind_framebuffer(scene_fbo)
        copy_fbo.delete
      end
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

    # Computes raw horizon ambient occlusion into a scratch target, then
    # applies an edge-preserving bilateral blur blended onto the color buffer.
    # Leaves texture units 6 and 7 unbound; `#paint_3d` rebinds the mesh textures afterwards.
    private def paint_ssao_3d(frame, ssao : Graphics::SSAO3D, depth : ::GL::Texture, scene_fbo : ::GL::Framebuffer) : Nil
      framebuffer = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
      LibGL.framebuffer_texture_2d(LibGL::FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, 0_u32, 0)
      raw_program = @ssao_program_3d ||= begin
        vertex = ::GL::VertexShader.new(shader_source(EDGE_VERTEX_3D))
        fragment = ::GL::FragmentShader.new(shader_source(SSAO_FRAGMENT_3D))
        vertex.compile
        fragment.compile
        ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      ensure
        vertex.try &.delete
        fragment.try &.delete
      end
      blur_program = @ssao_blur_program_3d ||= begin
        vertex = ::GL::VertexShader.new(shader_source(EDGE_VERTEX_3D))
        fragment = ::GL::FragmentShader.new(shader_source(SSAO_BLUR_FRAGMENT_3D))
        vertex.compile
        fragment.compile
        ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      ensure
        vertex.try &.delete
        fragment.try &.delete
      end

      ao_tex = ssao_texture_3d(frame.target)
      ao_fbo = ::GL::Framebuffer.new
      inverse = frame.inverse_view_projection
      eye = frame.eye
      settings = ssao.settings
      px_w, px_h = 1_f32 / frame.target.width, 1_f32 / frame.target.height
      tri_vao = (@edge_vao_3d ||= ::GL::VertexArray.new)
      begin
        # Pass 1A: raw GTAO into ao_tex
        ao_fbo.attach(ao_tex)
        raise Graphics::BackendError.new("Incomplete SSAO framebuffer") if CHECK_ERRORS && !ao_fbo.complete?
        raw_program.use
        @context.disable(LibGL::DEPTH_TEST)
        @context.disable(LibGL::CULL_FACE)
        @context.depth_mask(0_u8)
        @context.disable(LibGL::BLEND)
        @context.active_texture(LibGL::TEXTURE7)
        depth.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(7_u32, ::GL::Sampler.new(0_u32))
        @context.uniform1i(raw_program.uniform_location("depthImage"), 7)
        @context.uniform_matrix4fv(raw_program.uniform_location("inverseViewProjection"), 1, 0_u8, inverse.to_unsafe)
        @context.uniform4f(raw_program.uniform_location("ssaoEye"), eye.x, eye.y, eye.z, ssao.samples.to_f32)
        @context.uniform4f(raw_program.uniform_location("ssaoSettings"), settings[0], settings[1], settings[2], settings[3])
        @context.uniform2f(raw_program.uniform_location("pixelSize"), px_w, px_h)
        tri_vao.bind
        @context.draw_arrays(LibGL::TRIANGLES, 0, 3)

        # Pass 1B: bilateral edge-preserving blur blended onto scene color
        framebuffer.bind_framebuffer(scene_fbo)
        blur_program.use
        @context.enable(LibGL::BLEND)
        @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
        @context.active_texture(LibGL::TEXTURE7)
        depth.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(7_u32, ::GL::Sampler.new(0_u32))
        @context.uniform1i(blur_program.uniform_location("depthImage"), 7)
        @context.active_texture(LibGL::TEXTURE6)
        ao_tex.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(6_u32, ::GL::Sampler.new(0_u32))
        @context.uniform1i(blur_program.uniform_location("aoImage"), 6)
        @context.uniform_matrix4fv(blur_program.uniform_location("inverseViewProjection"), 1, 0_u8, inverse.to_unsafe)
        @context.uniform4f(blur_program.uniform_location("ssaoEye"), eye.x, eye.y, eye.z, ssao.samples.to_f32)
        @context.uniform4f(blur_program.uniform_location("ssaoSettings"), settings[0], settings[1], settings[2], settings[3])
        @context.uniform2f(blur_program.uniform_location("pixelSize"), px_w, px_h)
        @context.draw_arrays(LibGL::TRIANGLES, 0, 3)
      ensure
        ao_fbo.delete
        framebuffer.bind_framebuffer(scene_fbo)
        @context.active_texture(LibGL::TEXTURE7)
        LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
        @context.active_texture(LibGL::TEXTURE6)
        LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
        @context.active_texture(LibGL::TEXTURE0)
        framebuffer.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0)
        @context.enable(LibGL::DEPTH_TEST)
        @context.depth_mask(1_u8)
        reset_draw_state_3d
      end
    end

    # Blends edge lines over the color attachment. The depth texture is
    # detached while it is read, then reattached for the draws that follow.
    private def paint_edges_3d(frame, edges : Graphics::Edges3D, depth : ::GL::Texture) : Nil
      framebuffer = ::GL::FramebufferTarget.new(LibGL::FRAMEBUFFER)
      LibGL.framebuffer_texture_2d(LibGL::FRAMEBUFFER, LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, 0_u32, 0)
      program = @edge_program_3d ||= begin
        vertex = ::GL::VertexShader.new(shader_source(EDGE_VERTEX_3D))
        fragment = ::GL::FragmentShader.new(shader_source(EDGE_FRAGMENT_3D))
        vertex.compile
        fragment.compile
        ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
      ensure
        vertex.try &.delete
        fragment.try &.delete
      end
      program.use
      @context.disable(LibGL::DEPTH_TEST)
      @context.disable(LibGL::CULL_FACE)
      @context.depth_mask(0_u8)
      @context.enable(LibGL::BLEND)
      @context.active_texture(LibGL::TEXTURE7)
      depth.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(7_u32, ::GL::Sampler.new(0_u32))
      @context.uniform1i(program.uniform_location("depthImage"), 7)
      inv_vp = frame.inverse_view_projection
      @context.uniform_matrix4fv(program.uniform_location("inverseViewProjection"), 1, 0_u8, inv_vp.to_unsafe)
      eye = frame.eye
      @context.uniform4f(program.uniform_location("edgeEye"), eye.x, eye.y, eye.z, edges.depth_step)
      settings = edges.settings(frame.outline_scale)
      @context.uniform4f(program.uniform_location("edgeSettings"), settings[0], settings[1], settings[2], settings[3])
      color = edges.premultiplied
      @context.uniform4f(program.uniform_location("edgeColor"), color[0], color[1], color[2], color[3])
      @context.uniform2f(program.uniform_location("pixelSize"), 1_f32 / frame.target.width, 1_f32 / frame.target.height)
      (@edge_vao_3d ||= ::GL::VertexArray.new).bind
      @context.draw_arrays(LibGL::TRIANGLES, 0, 3)
      LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
      @context.active_texture(LibGL::TEXTURE0)
      framebuffer.framebuffer_texture2_d(LibGL::DEPTH_ATTACHMENT, LibGL::TEXTURE_2D, depth, 0)
      @context.enable(LibGL::DEPTH_TEST)
      @context.depth_mask(1_u8)
      reset_draw_state_3d
    end

    private def close_3d : Nil
      @edge_program_3d.try &.delete
      @edge_vao_3d.try &.delete
      @ssao_program_3d.try &.delete
      @ssao_blur_program_3d.try &.delete
      @ssao_3d.each_value(&.delete)
      @ssao_3d.clear
      @depth_3d.each_value(&.delete)
      @depth_3d.clear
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
    end
  end
end
