// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
export const particles = /* glsl */`
  attribute vec3 seed;
  uniform float count, progress, radius, pixel, distanceToRoom, scan, burst, flash;
  varying vec4 tint;

  void main() {
    float s = seed.x, h = seed.y;
    float arrival = float(gl_VertexID) / count;
    float travel = smoothstep(0., .14, progress - .30 - arrival * .46);
    float ready = smoothstep(.90, 1., progress);
    float phase = s * 628.32;
    vec3 drift = vec3(sin(phase), cos(phase * 2.37), sin(phase * 4.71));
    float loose = 1. - travel;
    vec3 pos = position + drift * radius * (.48 * loose * loose + .0022 * (1. - ready));
    pos += normal * radius * burst * (.22 + s * .85);
    vec4 view = modelViewMatrix * vec4(pos, 1.);
    gl_Position = projectionMatrix * view;
    float scale = distanceToRoom / max(.01, -view.z);
    float fog = clamp(.84 + (distanceToRoom + view.z) * .38 / radius, .38, 1.1);
    float beam = exp(-abs(h * 3. - scan) * 19.) * travel;
    vec3 blue = vec3(.169,.294,.847), orange = vec3(1.,.42,0.), amber = vec3(1.,.851,.451);
    vec3 color = mix(blue, orange, smoothstep(.02,.54,h));
    color = mix(color, amber, smoothstep(.54,1.,h));
    color += vec3(1.,.81,.54) * (beam * .94 + flash * (.42 + 2. * beam));
    float alpha = seed.z * fog * (.58 + .39*s) * (.78 + .22*ready);
    alpha *= (.31 + .69*travel) * (1. - smoothstep(.06,.90,burst));
    tint = vec4(color, alpha);
    gl_PointSize = pixel * clamp((1.29 + 1.24*s + beam*.96 + burst*3.) * scale, 1., 8.);
  }
`;

export const dust = /* glsl */`
  uniform float time, pixel, radius, progress;
  uniform vec3 center;
  varying vec4 tint;

  void main() {
    float s = float(gl_VertexID);
    vec3 p = position + .04 * sin(vec3(.64,.55,.43) * time + s);
    vec4 view = modelViewMatrix * vec4(center + radius * p, 1.);
    gl_Position = projectionMatrix * view;
    float twinkle = .5 + .5 * sin(s * 2.64 + time * 2.8);
    vec2 screen = abs(gl_Position.xy) / max(.001, gl_Position.w);
    float vignette = 1. - smoothstep(.68, 1.06, max(screen.x, screen.y));
    float fade = vignette * mix(1., .33, smoothstep(.3,.9,progress));
    vec3 color = mix(vec3(.36,.55,1.),vec3(1.,.68,.33),step(0., sin(s*1.73)));
    tint = vec4(color, fade * (.13 + .74 * twinkle * twinkle));
    gl_PointSize = pixel * (1. + 1.65 * twinkle + 2. * pow(twinkle, 18.));
  }
`;

export const sprite = /* glsl */`
  varying vec4 tint;
  void main() {
    float r = length(gl_PointCoord - .5);
    gl_FragColor = vec4(tint.rgb, tint.a * (1. - smoothstep(.09,.50,r)));
  }
`;
