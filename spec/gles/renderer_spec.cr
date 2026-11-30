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
