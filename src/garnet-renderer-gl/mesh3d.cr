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
    @skin_buffer_3d : ::GL::Buffer?

    # Screen-space outline shells (`Material3D#outline_pixels`). outline.x is
    # the width in target pixels, outline.yz the size of one pixel in NDC and
    # outline.w the view distance (clip w) beyond which the width thins.
    # The offset follows the projected normal's direction in pixels: the
    # derivative of the projected point along the normal, so it stays correct
    # off-centre under perspective. Scaling by w undoes the perspective divide.
    private OUTLINE_GLSL = <<-GLSL
      if (outline.x > 0.0 && hasNormal && gl_Position.w > 0.0) {
          vec4 along = viewProjection * vec4(worldNormal, 0.0);
          vec2 screen = (along.xy * gl_Position.w - gl_Position.xy * along.w) / outline.yz;
          float extent = length(screen);
          if (extent > 1e-12)
            gl_Position.xy += screen / extent * outline.x * length(normal) * outline.yz *
              (outline.w > 0.0 ? min(gl_Position.w, outline.w) : gl_Position.w);
        }
      GLSL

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

    private VERTEX_3D = <<-GLSL
      #version 330 core
      layout(location=0) in vec3 position;
      layout(location=1) in vec2 uv;
      layout(location=2) in vec3 normal;
      layout(location=3) in vec4 jointIndices;
      layout(location=4) in vec4 jointWeights;
      layout(location=5) in vec4 color;
      layout(std140) uniform JointPalette { mat4 joints[128]; };
      uniform mat4 models[32];
      uniform mat4 viewProjection;
      uniform bool hasUv;
      uniform bool hasNormal;
      uniform bool hasSkin;
      uniform bool hasColor;
      uniform vec4 outline;
      out vec4 vertexColor;
      out vec3 worldPosition;
      out vec3 worldNormal;
      out vec2 texcoord;
      void main() {
        mat4 model = models[gl_InstanceID];
        if (hasSkin) {
          ivec4 indices = ivec4(jointIndices);
          model *= joints[indices.x] * jointWeights.x + joints[indices.y] * jointWeights.y +
                   joints[indices.z] * jointWeights.z + joints[indices.w] * jointWeights.w;
        }
        vec4 p = vec4(position, 1.0);
        worldPosition = (model * p).xyz;
        mat3 basis = mat3(model);
        mat3 cofactor = mat3(cross(basis[1], basis[2]), cross(basis[2], basis[0]), cross(basis[0], basis[1]));
        worldNormal = hasNormal ? sign(dot(basis[0], cofactor[0])) * cofactor * normal : vec3(0.0);
        texcoord = hasUv ? uv : vec2(0.0);
        vertexColor = hasColor ? color : vec4(1.0);
        gl_Position = viewProjection * vec4(worldPosition, 1.0);
        #{OUTLINE_GLSL}
        gl_Position.z = 2.0 * gl_Position.z - gl_Position.w;
      }
      GLSL

    private FRAGMENT_3D = <<-GLSL
      #version 330 core
      in vec3 worldPosition;
      in vec3 worldNormal;
      in vec2 texcoord;
      in vec4 vertexColor;
      uniform sampler2D base;
      uniform vec4 tint;
      uniform int alphaMode;
      uniform float cutoff;
      uniform bool premultiplied;
      uniform bool unlit;
      uniform bool bottomUp;
      uniform vec4 uvU;
      uniform vec4 uvV;
      uniform vec4 environment[23];
      uniform vec4 spotCones[8];
      uniform vec4 diffuseProbe[6];
      uniform vec4 physical;
      uniform vec4 emission;
      uniform vec4 mapFlags;
      uniform sampler2D metallicRoughnessMap;
      uniform sampler2D normalMap;
      uniform sampler2D occlusionMap;
      uniform sampler2D emissiveMap;
      uniform sampler2D specularImage;
      uniform vec4 boundShadow[48];
      uniform vec4 cascadeShadow[15];
      uniform float boundShadowFlip;
      uniform sampler2D shadowImage;
      uniform mat4 shadowView;
      uniform vec4 shadow;
      uniform vec4 clipPlane;
      uniform highp sampler2D sceneDepthImage;
      uniform mat4 inverseViewProjection;
      uniform vec4 sceneDepthParams;
      out vec4 pixel;
      #{Graphics::PHYSICAL_LIGHT_SOURCE}
      vec2 mapUv(vec2 coord, float flag) {
        return flag < 0.0 ? vec2(coord.x, 1.0 - coord.y) : coord;
      }
      vec3 cubeShadowCoordinates(vec3 offset, mat4 viewInfo, vec2 extent) {
          vec3 a = abs(offset);
          vec3 face;
          int slot;
          if (a.x >= a.y && a.x >= a.z) {
              bool positive = offset.x >= 0.0;
              slot = positive ? 0 : 1;
              face = vec3(positive ? offset.z : -offset.z, offset.y, a.x);
          } else if (a.y >= a.z) {
              bool positive = offset.y >= 0.0;
              slot = positive ? 2 : 3;
              face = vec3(-offset.x, positive ? -offset.z : offset.z, a.y);
          } else {
              bool positive = offset.z >= 0.0;
              slot = positive ? 4 : 5;
              face = vec3(positive ? -offset.x : offset.x, offset.y, a.z);
          }
          float near = viewInfo[0].w, range = viewInfo[1].w;
          if (face.z < near || face.z > range) return vec3(0.0, 0.0, -1.0);
          vec2 margin = vec2(1.5, 1.0) / extent;
          vec2 uv = clamp(face.xy * vec2(0.5, -0.5) / face.z + 0.5, margin, 1.0 - margin);
          uv = (uv + vec2(float(slot % 3), float(slot / 3))) / vec2(3.0, 2.0);
          return vec3(uv, range / (range - near) * (1.0 - near / face.z));
      }
      void main() {
        if (dot(clipPlane.xyz, worldPosition) + clipPlane.w < 0.0) discard;
        vec3 point = vec3(texcoord, 1.0);
        vec2 uv = vec2(dot(uvU.xyz, point), dot(uvV.xyz, point));
        if (bottomUp) uv.y = 1.0 - uv.y;
        vec4 texel = texture(base, uv);
        float alpha = tint.a * texel.a * vertexColor.a;
        if (alphaMode == 1 && alpha < cutoff) discard;
        if (shadow.z == 2.0) {
          pixel = vec4(tint.rgb, 1.0);
          return;
        }
        if (shadow.z == 1.0) {
          vec3 encoded = fract(clamp(gl_FragCoord.z, 0.0, 0.99999994) * vec3(1.0, 255.0, 65025.0));
          encoded.xy -= encoded.yz / 255.0;
          pixel = vec4(encoded, 1.0);
          return;
        }
        if (alphaMode != 2) alpha = 1.0;
        if (alphaMode == 2 && sceneDepthParams.z > 0.0) {
          ivec2 dExtent = textureSize(sceneDepthImage, 0);
          float sceneD = texelFetch(sceneDepthImage, clamp(ivec2(floor(gl_FragCoord.xy)), ivec2(0), dExtent - 1), 0).r;
          if (sceneD < 1.0) {
            vec2 ndc = gl_FragCoord.xy * sceneDepthParams.xy * 2.0 - 1.0;
            ndc.y *= sceneDepthParams.w;
            vec4 sceneWorld = inverseViewProjection * vec4(ndc, sceneD, 1.0);
            float delta = length(sceneWorld.xyz / sceneWorld.w - worldPosition);
            alpha *= smoothstep(0.0, sceneDepthParams.z, delta);
          }
        }
        if (premultiplied) texel.rgb = texel.a > 0.0 ? texel.rgb / texel.a : vec3(0.0);
        vec3 normal = dot(worldNormal, worldNormal) > 0.0
          ? (gl_FrontFacing ? 1.0 : -1.0) * normalize(worldNormal)
          : normalize(cross(dFdx(worldPosition), dFdy(worldPosition)));
        vec3 mappedEmission = emission.rgb;
        float metallic = physical.y;
        float roughness = physical.z;
        float ambientOcclusion = 1.0;
        if (mapFlags.x != 0.0) {
            vec3 factors = texture(metallicRoughnessMap, mapUv(texcoord, mapFlags.x)).rgb;
            roughness *= factors.g;
            metallic *= factors.b;
        }
        if (mapFlags.y != 0.0) {
            vec3 encoded = texture(normalMap, mapUv(texcoord, mapFlags.y)).rgb;
            normal = garnetMappedNormal(normal, dFdx(worldPosition), dFdy(worldPosition),
                                         dFdx(texcoord), dFdy(texcoord), encoded, physical.w);
        }
        if (mapFlags.z != 0.0)
            ambientOcclusion = mix(1.0, texture(occlusionMap, mapUv(texcoord, mapFlags.z)).r, emission.w);
        if (mapFlags.w != 0.0)
            mappedEmission *= texture(emissiveMap, mapUv(texcoord, mapFlags.w)).rgb;
        vec3 albedo = texel.rgb * tint.rgb * vertexColor.rgb;
        vec3 toEye = environment[2].xyz - worldPosition;
        vec3 eye = toEye * inversesqrt(max(dot(toEye, toEye), 0.000001));
        vec3 light = environment[0].rgb;
        vec3 probe = garnetDiffuseProbe(normal, diffuseProbe[0].rgb, diffuseProbe[1].rgb,
            diffuseProbe[2].rgb, diffuseProbe[3].rgb, diffuseProbe[4].rgb, diffuseProbe[5].rgb);
        vec3 reflected = (light + probe) * albedo * (1.0 - metallic) * ambientOcclusion;
        if (physical.x > 0.0 && environment[21].z > 0.0)
          reflected += ambientOcclusion * garnetSpecularEnvironment(specularImage, normal, eye, albedo,
            metallic, roughness, environment[21].z, environment[21].w);
        float visibility = 1.0;
        bool directionalShadow = shadow.w == 1.0 || shadow.w == 3.0 || shadow.w == 4.0 || shadow.w == 5.0;
        if (shadow.w == 2.0) {
          vec3 q = cubeShadowCoordinates(worldPosition - shadowView[3].xyz, shadowView, vec2(textureSize(shadowImage, 0)));
          float depth = dot(texture(shadowImage, vec2(q.x, 1.0 - q.y)).rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));
          visibility = q.z - shadow.x > depth ? 1.0 - shadow.y : 1.0;
        } else if (shadow.w == 4.0 || shadow.w == 5.0) {
          mat4 cv0 = mat4(cascadeShadow[0], cascadeShadow[1], cascadeShadow[2], cascadeShadow[3]);
          mat4 cv1 = mat4(cascadeShadow[4], cascadeShadow[5], cascadeShadow[6], cascadeShadow[7]);
          mat4 cv2 = mat4(cascadeShadow[8], cascadeShadow[9], cascadeShadow[10], cascadeShadow[11]);
          visibility = garnetCascadeVisibility(shadowImage, worldPosition,
              cv0, cv1, cv2, cascadeShadow[12], cascadeShadow[13], cascadeShadow[14],
              vec2(textureSize(shadowImage, 0)), boundShadowFlip);
        } else if (directionalShadow) {
          vec4 projected = shadowView * vec4(worldPosition, 1.0);
          vec3 q = projected.xyz / projected.w;
          if (projected.w > 0.0 && all(lessThanEqual(abs(q.xy), vec2(1.0))) && q.z >= 0.0 && q.z <= 1.0) {
            vec2 uv = q.xy * 0.5 + 0.5;
            vec2 texelSize = 1.0 / vec2(textureSize(shadowImage, 0));
            int radius = shadow.w == 3.0 ? 1 : 0;
            float blocked = 0.0;
            for (int y = -radius; y <= radius; y++) {
              for (int x = -radius; x <= radius; x++) {
                float depth = dot(texture(shadowImage, uv + vec2(x, y) * texelSize).rgb, vec3(1.0, 1.0/255.0, 1.0/65025.0));
                blocked += q.z - shadow.x > depth ? 1.0 : 0.0;
              }
            }
            visibility = 1.0 - shadow.y * blocked / (radius == 1 ? 9.0 : 1.0);
          }
        }
        for (int i = 0; i < int(environment[0].w); i++) {
          vec4 source = environment[4 + 2*i];
          vec3 toLight = source.w > 0.0 ? source.xyz - worldPosition : source.xyz;
          float distance = max(length(toLight), 1e-6);
          float gain = source.w > 0.0 ? max(1.0 - distance / source.w, 0.0) : 1.0;
          vec4 beam = spotCones[i];
          gain *= garnetSpotGain(beam.xyz, environment[5 + 2*i].w, beam.w, toLight / distance);
          bool caster = (directionalShadow && source.w == 0.0) ||
              (shadow.w == 2.0 && source.w > 0.0 && length(source.xyz - shadowView[3].xyz) < 1e-4);
          float occlusion = caster ? visibility : 1.0;
          if (caster) visibility = 1.0;
          int slot = i * 6;
          vec4 settings = boundShadow[slot + 5];
          if (settings.z == 4.0 || settings.z == 5.0) {
            mat4 cv0 = mat4(cascadeShadow[0], cascadeShadow[1], cascadeShadow[2], cascadeShadow[3]);
            mat4 cv1 = mat4(cascadeShadow[4], cascadeShadow[5], cascadeShadow[6], cascadeShadow[7]);
            mat4 cv2 = mat4(cascadeShadow[8], cascadeShadow[9], cascadeShadow[10], cascadeShadow[11]);
            occlusion *= garnetCascadeVisibility(shadowImage, worldPosition,
                cv0, cv1, cv2, cascadeShadow[12], cascadeShadow[13], cascadeShadow[14],
                vec2(textureSize(shadowImage, 0)), boundShadowFlip);
          } else if (settings.z > 0.0) {
            mat4 view = mat4(boundShadow[slot], boundShadow[slot+1], boundShadow[slot+2], boundShadow[slot+3]);
            occlusion *= garnetBoundVisibility(shadowImage, worldPosition, view, boundShadow[slot+4], settings,
                vec2(textureSize(shadowImage, 0)), boundShadowFlip);
          }
          vec3 radiance = environment[5 + 2*i].rgb * gain * gain * occlusion;
          vec3 direction = toLight / distance;
          if (physical.x > 0.0)
              reflected += radiance * garnetPhysicalLight(albedo, normal, eye, direction, metallic, roughness);
          else
              light += radiance * max(dot(normal, direction), 0.0);
        }
        vec3 rgb = unlit ? albedo : (physical.x > 0.0 ? reflected + mappedEmission : albedo * light);
        float height = worldPosition.y - environment[3].x;
        float fog = environment[1].w * length(worldPosition - environment[2].xyz) *
            exp(clamp(-height * environment[2].w, -20.0, 20.0));
        // The fog lit by the first directional light, scattered toward the eye
        // (Henyey-Greenstein phase, scaled so even scattering is 1).
        vec3 fogOffset = worldPosition - environment[2].xyz;
        vec3 fogView = fogOffset / max(length(fogOffset), 1e-6);
        vec3 fogColor = environment[1].rgb;
        if (environment[3].y > 0.0) {
            for (int i = 0; i < int(environment[0].w); i++) {
                if (environment[4 + 2*i].w != 0.0) continue;
                float g = environment[3].z;
                float c = dot(fogView, normalize(length(environment[22].xyz) > 0.0 ? environment[22].xyz : environment[4 + 2*i].xyz));
                fogColor += environment[5 + 2*i].rgb * environment[3].y * (1.0 - g*g) / pow(max(1.0 + g*g - 2.0*g*c, 1e-4), 1.5);
                break;
            }
        }
        rgb = mix(rgb, fogColor, 1.0 - exp(-fog * fog));
        float localFog = environment[20].w * length(worldPosition - environment[2].xyz) *
            exp(clamp(-(worldPosition.y - environment[21].x) * environment[21].y, -20.0, 20.0));
        rgb = mix(rgb, environment[20].rgb, 1.0 - exp(-localFog * localFog));
        pixel = vec4(rgb * alpha, alpha);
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
      @context.active_texture(LibGL::TEXTURE1)
      shadow_texture.handle.bind(::GL::Texture::Target::Texture2D)
      shadow_texture.handle.parameter(LibGL::TEXTURE_MIN_FILTER, LibGL::NEAREST.to_i32)
      shadow_texture.handle.parameter(LibGL::TEXTURE_MAG_FILTER, LibGL::NEAREST.to_i32)
      @context.active_texture(LibGL::TEXTURE6)
      specular.handle.bind(::GL::Texture::Target::Texture2D)
      @context.bind_sampler(6_u32, map_sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat)))
      @context.active_texture(LibGL::TEXTURE0)
      ::GL::Buffer::Target::Uniform.bind_buffer_base(0_u32, skin_buffer_3d)
      environment = frame.environment.uniforms(frame.eye)
      environment[87] = 1_f32 if specular.bottom_up?
      spots = frame.environment.spot_uniforms
      probe = frame.environment.diffuse_probe_uniforms
      scene_env = frame.environment.scene_uniforms
      current = nil
      reset_draw_state_3d
      stage_skin_palettes_3d(draws)
      edges = frame.edges if frame.output.color?
      ssao = frame.ssao if frame.output.color?
      needs_scene_depth = frame.output.color? && draws.any? { |b| b.draw.material.reads_scene_depth? }
      inv_vp = needs_scene_depth ? frame.inverse_view_projection : (frame.view_projection.inverse? || Garnet::Math::Mat4.identity)
      first, last = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(draws) : {draws, [] of Graphics::DrawBatch3D}
      {first, last}.each_with_index do |phase, index|
      if index == 1
        next unless edges || ssao || needs_scene_depth
        paint_ssao_3d(frame, ssao, depth, scene_fbo, specular) if ssao
        paint_edges_3d(frame, edges, depth) if edges
        if needs_scene_depth
          sd_tex = snapshot_scene_depth_3d(frame.target, depth, scene_fbo)
          @context.active_texture(LibGL::TEXTURE7)
          sd_tex.bind(::GL::Texture::Target::Texture2D)
          @context.bind_sampler(7_u32, ::GL::Sampler.new(0_u32))
          @context.active_texture(LibGL::TEXTURE0)
        end
        vao.bind
        current = nil
      end
      phase.each do |batch|
        program = program_3d(frame.output.color? ? batch.draw.material.program : nil)
        unless program.same?(current)
          program.use
          skin_block = program.get_uniform_block_index("JointPalette".to_unsafe)
          program.uniform_block_binding(skin_block, 0_u32) unless skin_block == UInt32::MAX
          @context.uniform1i(program.uniform_location("base"), 0)
          @context.uniform1i(program.uniform_location("shadowImage"), 1)
          @context.uniform1i(program.uniform_location("specularImage"), 6)
          @context.uniform1i(program.uniform_location("sceneDepthImage"), 7)
          @context.uniform_matrix4fv(program.uniform_location("inverseViewProjection"), 1, 0_u8, inv_vp.to_unsafe)
          @context.uniform4fv(program.uniform_location("boundShadow[0]"), bound.size // 4, bound.to_unsafe)
          @context.uniform4fv(program.uniform_location("cascadeShadow[0]"), cascades.size // 4, cascades.to_unsafe)
          @context.uniform4fv(program.uniform_location("sceneEnv[0]"), 2, scene_env.to_unsafe)
          @context.uniform1f(program.uniform_location("boundShadowFlip"), shadow_texture.bottom_up? ? 1_f32 : 0_f32)
          shadow = frame.shadow
          shadow_mat = shadow.try(&.shader_transform) || Garnet::Math::Mat4.identity
          @context.uniform_matrix4fv(program.uniform_location("shadowView"), 1, 0_u8, shadow_mat.to_unsafe)
          @context.uniform4f(program.uniform_location("shadow"), shadow.try(&.bias) || 0_f32, shadow.try(&.strength) || 0_f32,
            frame.output.value.to_f32, shadow.try(&.shader_mode) || 0_f32)
          cp = frame.clip_plane_uniform
          @context.uniform4f(program.uniform_location("clipPlane"), cp[0], cp[1], cp[2], cp[3])
          vp = frame.view_projection
          @context.uniform_matrix4fv(program.uniform_location("viewProjection"), 1, 0_u8, vp.to_unsafe)
          @context.uniform4fv(program.uniform_location("environment[0]"), environment.size // 4, environment.to_unsafe)
          @context.uniform4fv(program.uniform_location("diffuseProbe[0]"), probe.size // 4, probe.to_unsafe)
          @context.uniform4fv(program.uniform_location("spotCones[0]"), spots.size // 4, spots.to_unsafe)
          current = program
          reset_draw_state_3d
        end
        draw_3d(frame, program, vao, batch)
      end
      end
    ensure
      @context.active_texture(LibGL::TEXTURE7)
      LibGL.bind_texture(LibGL::TEXTURE_2D, 0_u32)
      @context.active_texture(LibGL::TEXTURE0)
      @context.front_face(LibGL::CCW)
      @context.depth_mask(1_u8)
      @context.blend_func_separate(LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA, LibGL::ONE, LibGL::ONE_MINUS_SRC_ALPHA)
      unless @map_samplers_3d.empty?
        empty = ::GL::Sampler.new(0_u32)
        {0_u32, 2_u32, 3_u32, 4_u32, 5_u32, 6_u32}.each { |unit| @context.bind_sampler(unit, empty) }
      end
      vao.try &.unbind
      ::GL::Program.unuse
    end

    # State last sent while painting one frame. Draw calls only resend what
    # changed: geometry bindings, material uniforms, blend and cull state.
    @state_mesh : Tuple(UInt64, UInt64, UInt64, UInt64, UInt64, UInt64)? = nil
    @state_index_offset = 0
    @state_material : Graphics::Material3D? = nil
    @state_texture : UInt64? = nil
    @state_blend : Tuple(Graphics::Alpha3D, Bool)? = nil
    @state_cull : Bool? = nil

    private def reset_draw_state_3d : Nil
      @state_mesh = nil
      @state_index_offset = 0
      @state_material = nil
      @state_texture = nil
      @state_blend = nil
      @state_cull = nil
    end

    private def draw_3d(frame, program, vao, batch) : Nil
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
        bind_attribute_3d(vao, 5_u32, mesh.colors, 4)
        bind_attribute_3d(vao, 3_u32, skin.try(&.binding.joints), 4)
        bind_attribute_3d(vao, 4_u32, skin.try(&.binding.weights), 4)
        idx_slice = upload(mesh.indices, @indices)
        vao.index_buffer = idx_slice.buffer
        @state_index_offset = idx_slice.offset
        @context.uniform1i(program.uniform_location("hasUv"), mesh.uvs ? 1 : 0)
        @context.uniform1i(program.uniform_location("hasNormal"), mesh.normals ? 1 : 0)
        @context.uniform1i(program.uniform_location("hasColor"), mesh.colors ? 1 : 0)
        @context.uniform1i(program.uniform_location("hasSkin"), skin ? 1 : 0)
        @state_mesh = key
      end
      if skin && (offset = @skin_offsets[batch]?)
        ::GL::Buffer::Target::Uniform.bind_buffer_range(0_u32, skin_buffer_3d, LibC::SSizeT.new(offset), LibC::SSizeT.new(SKIN_BLOCK_BYTES))
      end
      unless @state_material == material
        resolved = prepare(material.texture || Graphics::Drawing.white)
        texture = resolved.handle
        unless @state_texture == Graphics.cache_key(texture)
          texture.bind(::GL::Texture::Target::Texture2D)
          @state_texture = Graphics.cache_key(texture)
        end
        # A sampler object avoids rewriting texture parameters, which forces
        # drivers to revalidate the texture on every draw.
        @context.bind_sampler(0_u32, map_sampler_3d(material.sampler.for_levels(resolved.levels)))
        physical = material.physical_uniforms
        @context.uniform4f(program.uniform_location("physical"), physical[0], physical[1], physical[2], physical[3])
        @context.uniform4f(program.uniform_location("emission"), physical[4], physical[5], physical[6], physical[7])
        flags = bind_physical_maps(program, material)
        @context.uniform4f(program.uniform_location("mapFlags"), flags[0], flags[1], flags[2], flags[3])
        tint = material.tint
        @context.uniform4f(program.uniform_location("tint"), tint.red, tint.green, tint.blue, tint.alpha)
        @context.uniform1i(program.uniform_location("alphaMode"), material.alpha.value)
        @context.uniform1f(program.uniform_location("cutoff"), material.cutoff)
        @context.uniform4f(program.uniform_location("sceneDepthParams"),
          1_f32 / frame.target.width, 1_f32 / frame.target.height, material.soft_depth, 1_f32)
        @context.uniform1i(program.uniform_location("unlit"), material.unlit? ? 1 : 0)
        @context.uniform1i(program.uniform_location("bottomUp"), resolved.bottom_up? ? 1 : 0)
        @context.uniform1i(program.uniform_location("premultiplied"), resolved.info.alpha_mode.premultiplied? ? 1 : 0)
        uv = material.uv_transform
        @context.uniform4f(program.uniform_location("uvU"), uv[0], uv[1], uv[2], uv[3])
        @context.uniform4f(program.uniform_location("uvV"), uv[4], uv[5], uv[6], uv[7])
        params = material.parameters
        @context.uniform4f(program.uniform_location("userParameters"), params[0], params[1], params[2], params[3])
        target = frame.target
        @context.uniform4f(program.uniform_location("outline"), frame.outline_pixels(material),
          2_f32 / target.width, 2_f32 / target.height, material.outline_distance)
        @state_material = material
      end
      floats = @model_floats
      batch.each_transform do |matrix, i|
        16.times { |k| floats[i * 16 + k] = matrix.unsafe_fetch(k) }
      end
      @context.uniform_matrix4fv(program.uniform_location("models[0]"), batch.size, 0_u8, floats.to_unsafe)
      @context.draw_elements_instanced(LibGL::TRIANGLES, mesh.indices.size, LibGL::UNSIGNED_INT, Pointer(Void).new(@state_index_offset.to_u64), batch.size)
    end

    private def bind_physical_maps(program, material) : StaticArray(Float32, 4)
      flags = StaticArray(Float32, 4).new(0_f32)
      material.physical_maps.each_with_index do |map, index|
        name = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}[index]
        location = program.uniform_location(name)
        next if location < 0
        unless map
          @context.uniform1i(location, 0)
          next
        end
        unit = (2 + index).to_u32
        @context.active_texture(LibGL::TEXTURE0 + unit)
        native = prepare(map.texture)
        native.handle.bind(::GL::Texture::Target::Texture2D)
        flags[index] = native.bottom_up? ? -1_f32 : 1_f32
        @context.bind_sampler(unit, map_sampler_3d(map.sampler.for_levels(native.levels)))
        @context.uniform1i(location, unit.to_i32)
      end
      flags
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

    # Bytes of the JointPalette uniform block; every bound range must cover it.
    SKIN_BLOCK_BYTES = Graphics::SkinPose3D::MAX_JOINTS * 64
    @skin_offsets = Hash(Graphics::DrawBatch3D, Int32).new.compare_by_identity
    @skin_floats = [] of Float32
    # Reused instance-transform staging for one batch (up to MAX_INSTANCES).
    @model_floats = Array(Float32).new(Graphics::DrawBatch3D::MAX_INSTANCES * 16, 0_f32)
    @skin_capacity = 0

    # Writes every skinned draw's joint palette for this pass into one buffer
    # with a single upload, and records each draw's range. Rewriting a shared
    # palette between draws would stall the driver on every skinned draw.
    private def stage_skin_palettes_3d(draws) : Nil
      @skin_offsets.clear
      stride = SKIN_BLOCK_BYTES
      count = draws.count(&.draw.skin)
      return if count == 0
      needed = count * stride // 4
      # Grow-only staging reused across frames to avoid per-frame large allocations.
      @skin_floats.concat(Array(Float32).new(needed - @skin_floats.size, 0_f32)) if @skin_floats.size < needed
      floats = @skin_floats
      slot = 0
      draws.each do |batch|
        next unless skin = batch.draw.skin
        base = slot * stride // 4
        skin.each_matrix_value { |i, value| floats[base + i] = value }
        @skin_offsets[batch] = slot * stride
        slot += 1
      end
      target = ::GL::Buffer::Target::Uniform
      target.bind_buffer(skin_buffer_3d)
      bytes = LibC::SSizeT.new(needed * sizeof(Float32))
      # Orphan the previous storage so the upload never waits on the GPU.
      target.buffer_data(bytes, floats.to_unsafe.as(Void*), LibGL::STREAM_DRAW)
      ::GL.keep_alive(floats)
    end

    private def skin_buffer_3d : ::GL::Buffer
      @skin_buffer_3d ||= begin
        buffer = ::GL::Buffer.new
        target = ::GL::Buffer::Target::Uniform
        target.bind_buffer(buffer)
        target.buffer_data(LibC::SSizeT.new(Graphics::SkinPose3D::MAX_JOINTS * 64), Pointer(Void).null, LibGL::STREAM_DRAW)
        buffer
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
        @material_programs_3d[custom] ||= make_program_3d(custom.glsl || raise ArgumentError.new("Material requires a GLSL shader artifact"))
      else
        @program_3d ||= make_program_3d(FRAGMENT_3D)
      end
    end

    private def make_program_3d(source : String) : ::GL::Program
      vertex = ::GL::VertexShader.new(shader_source(VERTEX_3D))
      fragment = ::GL::FragmentShader.new(shader_source(source))
      vertex.compile
      fragment.compile
      ::GL::Program.create([vertex.as(::GL::Shader), fragment.as(::GL::Shader)])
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
    private def paint_ssao_3d(frame, ssao : Graphics::SSAO3D, depth : ::GL::Texture, scene_fbo : ::GL::Framebuffer, specular : NativeTexture) : Nil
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
        specular.handle.bind(::GL::Texture::Target::Texture2D)
        @context.bind_sampler(6_u32, map_sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat)))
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
      @skin_buffer_3d.try &.delete
      @material_programs_3d.each_value(&.delete)
      @material_programs_3d.clear
      @map_samplers_3d.each_value(&.delete)
      @map_samplers_3d.clear
    end
  end
end
