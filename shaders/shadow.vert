#version 450

layout(std140, set = 0, binding = 0) uniform ShadowData {
    mat4 shadow_projection;
} shadow_data;

layout(std140, set = 1, binding = 0) uniform ModelData {
    mat4 model_matrix;
} model_data;

layout(location = 0) in vec3 inPosition;

void main() {
    gl_Position = shadow_data.shadow_projection * model_data.model_matrix * vec4(inPosition, 1.0);
}
