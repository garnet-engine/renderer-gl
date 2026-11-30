require "glfw"

# DEPRECATED: A stub that installs no-op callbacks. Use `Garnet::Input::Plugin`
# with `Garnet::App::Desktop` or `Garnet::Platform::GLFWInput`.
class Garnet::OpenGL::Systems::Input < Garnet::System
  def initialize(@window : GLFW::Window)
    @window.on_key do |*event|
      # puts "key event"
      # pp event
      # app.event_queue << Garnet::Events::Key.new(event.action, action.key)
    end

    @window.on_mouse_button do |*event|
      # puts "mouse button event"
      # pp event

      # case event.action
      # when GLFW::Action::Press
      #   app.event_queue << Garnet::Events::MousePressed.new(event.mouse_button)
      # when GLFW::Action::Release
      #   app.event_queue << Garnet::Events::MouseReleased.new(event.mouse_button)
      # end
    end

    @window.on_cursor_position do |*event|
      # puts "cursor move event"
      # pp event
      # app.event_queue << Garnet::Events::Moved.new(event.x, event.y)
    end

    @window.on_scroll do |*event|
      # puts "scroll event"
      # pp event
      # app.event_queue << Garnet::Events::Scrolled.new(event.x, event.y)
    end
  end

  def update(entity, delta_time)
  end
end
