// WGSL port of assets/shaders/slang_modules/environment.slang of
// https://github.com/zzxzzk115/pixelwise-viewpoint-warping-for-stereo-view-synthesis-public.
// Differences forced by WebGPU or the web scene are marked "WebGPU:". The repository holds the
// reference implementation.
//
// Environment (sky) radiance as a function of the world-space ray direction. Two sources share
// the interface: an analytic gradient sky with a sun disc, and an equirectangular HDR map.
// Radiance is linear and unbounded.
// WebGPU: the sky parameters of LightBlock are constants with the defaults of
// RenderSettings::Lighting::Environment (intensity 1, map yaw 0). The map is the one the paper
// passes with --env-map (citrus_orchard_puresky_4k.hdr); the analytic sky is shown until it has
// loaded. Reference only; see the repository for the implementation.
export const paperSkyWgsl = /* wgsl */ `
const SKY_ZENITH = vec3<f32>(0.10, 0.22, 0.46);
const SKY_HORIZON = vec3<f32>(0.62, 0.70, 0.82);
const SKY_GROUND = vec3<f32>(0.16, 0.14, 0.12);
const SKY_INTENSITY = 1.0;
const SKY_COS_SUN_RADIUS = 0.99965732; // cos(1.5 degrees)
const SKY_SUN_RADIANCE = 12.0;

// environmentEquirectUv: latitude/longitude texture coordinate of a direction. u is measured from
// the -Z axis, so that -Z maps to the center of the map. yawTurns is 0.
fn paperEquirectUv(dir : vec3<f32>) -> vec2<f32> {
  let phi = atan2(dir.x, -dir.z);
  let theta = acos(clamp(dir.y, -1.0, 1.0));
  return vec2<f32>(phi * 0.15915494309 + 0.5, theta * 0.31830988618);
}

// evalEnvironmentMap: radiance from the equirectangular map. Texture and sampler are parameters,
// so the module declares no bindings. Level 0 is sampled explicitly: screen-space derivatives of
// the latitude/longitude coordinate are discontinuous at the u seam.
fn evalPaperSkyMap(map : texture_2d<f32>, samp : sampler, dir : vec3<f32>) -> vec3<f32> {
  return textureSampleLevel(map, samp, paperEquirectUv(normalize(dir)), 0.0).rgb * SKY_INTENSITY;
}

// evalEnvironment: analytic sky, a zenith/horizon/ground gradient with a sun disc and a halo
// around it. The gradient does not depend on the sun direction. toSun is the direction opposite
// to the one in which the directional light travels; sunColor is the directional light color.
fn evalPaperSky(dirIn : vec3<f32>, toSun : vec3<f32>, sunColor : vec3<f32>) -> vec3<f32> {
  let dir = normalize(dirIn);
  let h = clamp(dir.y, -1.0, 1.0);
  var color : vec3<f32>;
  if (h >= 0.0) {
    // The square root concentrates the gradient near the horizon.
    color = mix(SKY_HORIZON, SKY_ZENITH, sqrt(h));
  } else {
    color = mix(SKY_HORIZON, SKY_GROUND, clamp(-h * 4.0, 0.0, 1.0));
  }
  // Halo, then the disc where the direction is within the sun's angular radius.
  let mu = dot(dir, normalize(toSun));
  color += sunColor * pow(clamp(mu, 0.0, 1.0), 64.0) * 0.35;
  if (mu >= SKY_COS_SUN_RADIUS) { color += sunColor * SKY_SUN_RADIANCE; }
  return color * SKY_INTENSITY;
}
`;
