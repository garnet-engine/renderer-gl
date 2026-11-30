#version 410 core

layout (location = 0) in vec2 inVertex;
layout (location = 1) in vec2 inTexCoords;

out vec2 TexCoords;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform float z;

void main()
{
    TexCoords = inTexCoords;
    gl_Position = projection * view * model * vec4(inVertex.xy, z, 1.0);
}
