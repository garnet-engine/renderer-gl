require "spec"
require "egl"
require "garnet-renderer-gl"
require "garnet-graphics-testing"

it "renders the generic profile through a real GLES 3 context" do
  EGL::Context.open(32, 24) do
    GL::Context.open do
      renderer = Garnet::OpenGL::Renderer.new
      begin
        renderer.profile.should eq(GL::Profile::GLES)
        output = renderer.render(Garnet::Graphics::Testing.draws, Garnet::Graphics::RenderTarget.new(32, 24))
        bytes = renderer.readback(output).pixels.to_a
        bytes.any? { |v| v != 0 }.should be_true
        nested = renderer.render([Garnet::Graphics::Draw.new(Garnet::Graphics::Testing.quad,
          Garnet::Graphics::Material.new(Garnet::Graphics::TextureRegion.new(output)))], Garnet::Graphics::RenderTarget.new(32, 24))
        renderer.readback(nested).pixels.to_a.should eq(bytes)
        renderer.evict
        renderer.readback(output).pixels.to_a.should eq(bytes)
      ensure
        renderer.close
      end
    end
  end
end

it "renders the wireframe debug view solid on GLES, which has no polygon modes" do
  EGL::Context.open(16, 16) do
    GL::Context.open do
      renderer = Garnet::OpenGL::Renderer.new
      begin
        draws = [Garnet::Graphics::Draw3D.new(Garnet::Graphics::Mesh3D::PLANE, Garnet::Math::Mat4.identity.translate(-0.5_f32, 0.5_f32, 0.5_f32))]
        target = Garnet::Graphics::RenderTarget.new(16, 16)
        frame = Garnet::Graphics::Frame3D.new(draws, Garnet::Math::Mat4.identity, target,
          debug_view: Garnet::Graphics::DebugView3D::Wireframe)
        image = renderer.readback(renderer.render(frame))
        start = 8 * image.row_stride + 8 * 4
        image.pixels[start + 3].should eq(255)
        image.pixels[start + 2].should eq(255)
        renderer.gpu_timings.should be_nil
      ensure
        renderer.close
      end
    end
  end
end
