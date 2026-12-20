require "spec"
require "garnet-platform-glfw"
require "../src/garnet-renderer-gl"

private alias GG = Garnet::Graphics

private def gl_quad_mesh(*, tangents : Bool = false, morph : Bool = false) : GG::Mesh3D
  positions = GG::Stream(Float32).new([
    -1_f32, -1_f32, 0_f32,
    1_f32, -1_f32, 0_f32,
    1_f32, 1_f32, 0_f32,
    -1_f32, 1_f32, 0_f32,
  ])
  normals = GG::Stream(Float32).new([0_f32, 0_f32, 1_f32] * 4)
  uvs = GG::Stream(Float32).new([0_f32, 0_f32, 1_f32, 0_f32, 1_f32, 1_f32, 0_f32, 1_f32])
  indices = GG::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
  tan = tangents ? GG::Stream(Float32).new([1_f32, 0_f32, 0_f32, 1_f32] * 4) : nil
  morphs = morph ? [GG::MorphTarget3D.new(GG::Stream(Float32).new([0_f32, 0_f32, 0.5_f32] * 4))] : [] of GG::MorphTarget3D
  GG::Mesh3D.new(positions, indices, uvs: uvs, normals: normals, tangents: tan, morph_targets: morphs)
end

private def gl_center_rgb(image : GG::Image) : Tuple(UInt8, UInt8, UInt8)
  px = image.width // 2
  py = image.height // 2
  off = py * image.row_stride + px * 4
  {image.pixels[off], image.pixels[off + 1], image.pixels[off + 2]}
end

describe "Garnet::OpenGL::Renderer Tier 1 Graphics" do
  it "keeps optional mesh samplers complete when a UI surface is the first 3D draw" do
    Garnet::Platform::GLFWHost.open(32, 32, "World UI", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        # Sample every optional input explicitly. Drivers can silently supply
        # black for an incomplete texture even when the GL error flag is clear.
        shader = GG::Fragment3D.new(GG::Shaders::Mesh3D::MESH3D_FRAGMENT, glsl: <<-GLSL)
          #version 330
          uniform sampler2D garnet_sampler0, garnet_sampler3, garnet_sampler4;
          uniform sampler2D garnet_sampler5, garnet_sampler6, garnet_sampler8, garnet_sampler10;
          out vec4 color;
          void main() {
            vec2 uv = vec2(0.5);
            color = texture(garnet_sampler0, uv) * texture(garnet_sampler3, uv)
                  * texture(garnet_sampler4, uv) * texture(garnet_sampler5, uv)
                  * texture(garnet_sampler6, uv) * texture(garnet_sampler8, uv)
                  * texture(garnet_sampler10, uv);
          }
          GLSL
        target = GG::RenderTarget.new(32, 32)
        drawing = GG::Drawing.record do |canvas|
          canvas.scale(32_f32, 32_f32)
          canvas.draw_mesh(GG::Drawing.quad, GG::Material.new(GG::TextureRegion.new(GG::Drawing.white),
            tint: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32)))
        end
        material = GG::Material3D.new(unlit: true, alpha: :blend, casts_shadow: false, program: shader)
        draw = GG::Draw3D.new(gl_quad_mesh, Garnet::Math::Mat4.identity,
          material: material, surface: GG::Surface3D.new(drawing, target))
        frame = GG::Frame3D.new([draw], Garnet::Math::Mat4.identity, target, Garnet::Color::BLACK)
        renderer.with_frame_targets do
          gl_center_rgb(renderer.readback(renderer.render(frame))).should eq({255_u8, 0_u8, 0_u8})
        end
      ensure
        renderer.close
      end
    end
  end

  it "reports GPU timings via GL_TIME_ELAPSED, renders 256-light Forward+, SH9 probes, Multiply, SSR, TAA, and MotionBlur3D" do
    Garnet::Platform::GLFWHost.open(32, 32, "Tier1GL", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        renderer.features.max_lights_per_view.should eq(256)
        timings = renderer.gpu_timings.should_not be_nil
        timings.enabled = true

        mesh = gl_quad_mesh(tangents: true, morph: true)
        eye = Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
        vp = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32) *
             Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))

        # Forward+ extra light in slot 12 (> 8 uniform lights)
        lights = Array(GG::Light3D).new(16) do |idx|
          if idx == 12
            GG::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, 2_f32), 10_f32,
              color: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), intensity: 4_f32)
          else
            GG::Light3D.point(Garnet::Math::Vec3.new(50_f32, 50_f32, 50_f32), 1_f32, intensity: 0_f32)
          end
        end
        env = GG::Environment3D.new(ambient: Garnet::Color::BLACK, lights: lights)
        frame = GG::Frame3D.new(
          [GG::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GG::Material3D.new)],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye
        )
        img = renderer.readback(renderer.render(frame))
        r, g, b = gl_center_rgb(img)
        r.should be > 150
        g.should be < 20
        b.should be < 20

        # GPU ProbeVolume3D SH9 irradiance
        bounds = Garnet::Math::Bounds3D.new(Garnet::Math::Vec3.new(-2_f32, -2_f32, -2_f32), Garnet::Math::Vec3.new(2_f32, 2_f32, 2_f32))
        probes = GG::ProbeVolume3D.new(bounds, 2, 2, 2)
        probes.bake([] of GG::Light3D, ambient: Garnet::Color.new(0_f32, 0.8_f32, 0.2_f32, 1_f32))
        dark_env = GG::Environment3D.new(ambient: Garnet::Color::BLACK, lights: [] of GG::Light3D)
        phys = GG::Material3D.new(physical: GG::PhysicalMaterial3D.new(metallic: 0_f32, roughness: 1_f32))
        probe_frame = GG::Frame3D.new(
          [GG::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: phys, morph_weights: [0.5_f32])],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: dark_env, eye: eye
        )
        probe_frame.probe_volume = probes
        pr, pg, pb = gl_center_rgb(renderer.readback(renderer.render(probe_frame)))
        pg.should be > 120
        pr.should be < 20
        pb.should be > 20

        # Alpha3D::Multiply
        mul_mat = GG::Material3D.new(tint: Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32), alpha: GG::Alpha3D::Multiply, unlit: true)
        mul_frame = GG::Frame3D.new(
          [GG::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mul_mat)],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::WHITE, environment: dark_env, eye: eye
        )
        mr, mg, mb = gl_center_rgb(renderer.readback(renderer.render(mul_frame)))
        mr.should be < 20
        mg.should be > 200
        mb.should be < 20

        # Combined SSR + TAA + MotionBlur3D (also advances frames so GL_TIME_ELAPSED resolves)
        post_frame = GG::Frame3D.new(
          [GG::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GG::Material3D.new(unlit: true, tint: Garnet::Color.new(0.4_f32, 0.6_f32, 0.8_f32, 1_f32)))],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: dark_env, eye: eye
        )
        post_frame.ssr = GG::SSR3D.new
        post_frame.taa = GG::TAA3D.new
        post_frame.motion_blur = GG::MotionBlur3D.new(0.5_f32)
        post_r, post_g, post_b = gl_center_rgb(renderer.readback(renderer.render(post_frame)))
        post_b.should be > post_r
        post_g.should be > post_r

        # Ensure GL timer queries resolved at least one frame
        timings.frames.should be > 0
        timings.latest.should_not be_empty

        # GPU MorphTarget3D vertex displacement
        offscreen_pos = GG::Stream(Float32).new([
          5_f32, -1_f32, 0_f32, 7_f32, -1_f32, 0_f32, 7_f32, 1_f32, 0_f32, 5_f32, 1_f32, 0_f32,
        ])
        shift_delta = GG::Stream(Float32).new([
          -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32,
        ])
        morph_mesh = GG::Mesh3D.new(offscreen_pos, GG::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
          morph_targets: [GG::MorphTarget3D.new(shift_delta)])
        unlit_white = GG::Material3D.new(unlit: true, tint: Garnet::Color::WHITE)
        f_unmorphed = GG::Frame3D.new([GG::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [0_f32])],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: dark_env, eye: eye)
        gl_center_rgb(renderer.readback(renderer.render(f_unmorphed)))[0].should eq(0_u8)
        f_morphed = GG::Frame3D.new([GG::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [1_f32])],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: dark_env, eye: eye)
        gl_center_rgb(renderer.readback(renderer.render(f_morphed)))[0].should be > 200_u8

        # Box-projected cubemap ReflectionProbe3D
        cube = GG::CubeMapData.solid(2, Garnet::Color.new(0_f32, 0.3_f32, 1_f32, 1_f32))
        refl_probe = GG::ReflectionProbe3D.new(bounds, cubemap: cube, intensity: 1.5_f32)
        mirror = GG::Material3D.new(physical: GG::PhysicalMaterial3D.new(metallic: 1_f32, roughness: 0.05_f32))
        refl_frame = GG::Frame3D.new([GG::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mirror)],
          vp, GG::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: dark_env, eye: eye)
        refl_frame.reflection_probe = refl_probe
        rr, _rg, rb = gl_center_rgb(renderer.readback(renderer.render(refl_frame)))
        rb.should be > 150_u8
        rr.should be < 20_u8

        if renderer.features.compute?
          grid = GG::ClusterGrid3D.new(4, 4, 4)
          pass, grid_buf, _index_buf = grid.build_compute_pass(
            [GG::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, -5_f32), 20_f32)],
            Garnet::Math::Mat4.identity,
            Garnet::Math::Mat4.perspective(1_f32, 1_f32, 0.1_f32, 100_f32),
            near: 0.1_f32, far: 100_f32
          )
          renderer.dispatch_compute(pass)
          bytes = renderer.readback_storage(grid_buf)
          bytes.size.should eq(grid_buf.byte_size)
        end
      ensure
        renderer.close
      end
    end
  end
end
