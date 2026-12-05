require "spec"
require "garnet-platform-glfw"
require "../src/garnet-renderer-gl"

private alias G2G = Garnet::Graphics

private def gl_pixel_rgba(image : G2G::Image, x : Int32, y : Int32) : Tuple(UInt8, UInt8, UInt8, UInt8)
  off = y * image.row_stride + x * 4
  {image.pixels[off], image.pixels[off + 1], image.pixels[off + 2], image.pixels[off + 3]}
end

private def gl_synthetic_msdf_texture(size : Int32 = 32) : G2G::Texture
  pixels = Bytes.new(size * size * 4)
  half = size * 0.5_f32
  box = size * 0.25_f32
  size.times do |y|
    size.times do |x|
      dx = (x + 0.5_f32 - half).abs - box
      dy = (y + 0.5_f32 - half).abs - box
      dist = if dx > 0_f32 && dy > 0_f32
               ::Math.sqrt(dx * dx + dy * dy).to_f32
             else
               {dx, dy}.max
             end
      norm = (0.5_f32 - dist / 4_f32).clamp(0_f32, 1_f32)
      v = (norm * 255_f32).round.to_u8
      off = (y * size + x) * 4
      pixels[off] = v
      pixels[off + 1] = v
      pixels[off + 2] = v
      pixels[off + 3] = v
    end
  end
  G2G::Texture.new(G2G::Image.new(size, size, pixels))
end

describe "Garnet::OpenGL::Renderer 2D Shadows, Material2D, MSDF & Fragment2D" do
  it "renders GPU 2D Occluder2D shadows, Material2D specular maps, MsdfTextEffect, and custom Fragment2D" do
    Garnet::Platform::GLFWHost.open(64, 64, "Lighting2DGL", visible: false) do |_host|
      renderer = Garnet::OpenGL::Renderer.new
      begin
        white = G2G::Texture.new(G2G::Image.new(64, 64, Bytes.new(64 * 64 * 4, 255_u8)))
        spec = G2G::Texture.new(G2G::Image.new(64, 64, Bytes.new(64 * 64 * 4, 255_u8)))

        lighting = G2G::Lighting2D.new(Garnet::Color.new(0.05_f32, 0.05_f32, 0.05_f32, 1_f32))
        lighting.add_light(G2G::Light2D.point(
          Garnet::Math::Vec2.new(16_f32, 32_f32), 120_f32,
          Garnet::Color::WHITE, 2_f32, height: 12_f32, casts_shadows: true
        ))
        lighting.add_occluder(G2G::Occluder2D.new([
          Garnet::Math::Vec2.new(32_f32, 4_f32),
          Garnet::Math::Vec2.new(32_f32, 60_f32),
        ], closed: false))

        shadow_pass = G2G::Lighting2DPass.new(lighting, 64, 64)
        drawing = G2G::Drawing.record do |rec|
          rec.effects(G2G::EffectChain.new([shadow_pass.as(G2G::ImageEffect)])) do
            rec.draw_image(G2G::TextureRegion.new(white), 64_f32, 64_f32)
          end
        end
        img = renderer.readback(renderer.render(drawing, G2G::RenderTarget.new(64, 64)))
        lit_r, _, _, _ = gl_pixel_rgba(img, 20, 32)
        shadow_r, _, _, _ = gl_pixel_rgba(img, 48, 32)
        lit_r.should be > 140
        shadow_r.should be < 35

        mat2d = G2G::Material2D.new(specular_map: spec, shininess: 8_f32)
        spec_pass = G2G::Lighting2DPass.new(lighting, 64, 64, mat2d)
        gray = G2G::Texture.new(G2G::Image.new(64, 64, Bytes.new(64 * 64 * 4) { |i| i % 4 == 3 ? 255_u8 : 76_u8 }))
        diffuse_only = renderer.readback(renderer.render(
          G2G::Drawing.record do |rec|
            rec.effects(G2G::EffectChain.new([shadow_pass.as(G2G::ImageEffect)])) do
              rec.draw_image(G2G::TextureRegion.new(gray), 64_f32, 64_f32)
            end
          end,
          G2G::RenderTarget.new(64, 64)
        ))
        with_spec = renderer.readback(renderer.render(
          G2G::Drawing.record do |rec|
            rec.effects(G2G::EffectChain.new([spec_pass.as(G2G::ImageEffect)])) do
              rec.draw_image(G2G::TextureRegion.new(gray), 64_f32, 64_f32)
            end
          end,
          G2G::RenderTarget.new(64, 64)
        ))
        diff_r, _, _, _ = gl_pixel_rgba(diffuse_only, 16, 32)
        spec_r, _, _, _ = gl_pixel_rgba(with_spec, 16, 32)
        spec_r.should be > diff_r + 20

        msdf_tex = gl_synthetic_msdf_texture(32)
        msdf_mat = G2G::Material.new(
          G2G::TextureRegion.new(msdf_tex),
          G2G::Sampler.new(G2G::Filter::Linear),
          tint: Garnet::Color::WHITE,
          effect: G2G::MsdfTextEffect.new(4_f32, mode: G2G::MsdfMode::Mtsdf)
        )
        msdf_drawing = G2G::Drawing.record do |rec|
          rec.scale(32_f32, 32_f32)
          rec.draw_mesh(G2G::Drawing.quad, msdf_mat)
        end
        msdf_img = renderer.readback(renderer.render(msdf_drawing, G2G::RenderTarget.new(32, 32)))
        _, _, _, inside_a = gl_pixel_rgba(msdf_img, 16, 16)
        _, _, _, outside_a = gl_pixel_rgba(msdf_img, 2, 2)
        inside_a.should be > 230
        outside_a.should be < 20

        fragment = G2G::Fragment2D.new(
          G2G::Shaders::Draw2D::COLOR_MATRIX_FRAGMENT,
          G2G::Shaders::Draw2D::ColorMatrixParams
        )
        block = G2G::Shaders::Draw2D::ColorMatrixParams.new
        block.set_coefficients(0, StaticArray[1_f32, 0_f32, 0_f32, 0_f32])
        block.set_coefficients(4, StaticArray[0_f32, 0_f32, 1_f32, 0_f32])
        custom_pass = G2G::CanvasShaderPass.new(fragment, G2G::ShaderParameters.new(block))
        custom_img = renderer.readback(renderer.render(
          G2G::Drawing.record do |rec|
            rec.effects(G2G::EffectChain.new([custom_pass.as(G2G::ImageEffect)])) do
              rec.draw_image(G2G::TextureRegion.new(white), 32_f32, 32_f32)
            end
          end,
          G2G::RenderTarget.new(32, 32)
        ))
        cr, cg, cb, ca = gl_pixel_rgba(custom_img, 16, 16)
        cr.should be > 230
        cg.should be < 15
        cb.should be < 15
        ca.should be > 230
      ensure
        renderer.close
      end
    end
  end
end
