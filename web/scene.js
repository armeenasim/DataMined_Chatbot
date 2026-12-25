// Enhanced 3D food scene: burger with particle effects, animated lighting, and improved visuals
import * as THREE from './vendor/three.module.js';

const canvas = document.getElementById('scene');
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
catch { canvas.replaceWith(Object.assign(document.createElement('p'), { textContent: '3D view could not be loaded in this browser.' })); }

if (renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.2;
  
  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0x06343a, 8, 16);
  
  const cam = new THREE.PerspectiveCamera(35, 1, .1, 100);
  scene.add(new THREE.HemisphereLight(0xfff4dd, 0x0b4a52, 1.8));
  const sun = new THREE.DirectionalLight(0xffe2b0, 2.8);
  sun.position.set(4, 7, 5); sun.castShadow = true; 
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = sun.shadow.camera.bottom = -6;
  sun.shadow.camera.right = sun.shadow.camera.top = 6;
  scene.add(sun);
  const rim = new THREE.DirectionalLight(0xe5346b, 2.2); 
  rim.position.set(-6, 2, -3); scene.add(rim);
  
  // Add accent light for drama
  const accent = new THREE.PointLight(0xffb000, 1.5, 10);
  accent.position.set(0, 3, 2);
  scene.add(accent);

  const mat = (c, r = .6, m = 0) => new THREE.MeshStandardMaterial({ 
    color: c, roughness: r, metalness: m, envMapIntensity: .8 
  });
  const mesh = (g, m) => { const o = new THREE.Mesh(g, m); o.castShadow = o.receiveShadow = true; return o; };
  const lathe = (pts, m) => mesh(new THREE.LatheGeometry(pts.map(p => new THREE.Vector2(...p)), 64), m);
  const wavy = (radius, amp, waves, thick, color) => {          // lettuce / patty: ruffled disc with enhanced detail
    const g = new THREE.CylinderGeometry(radius, radius, thick, 128, 2);
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i), z = p.getZ(i), a = Math.atan2(z, x), d = Math.hypot(x, z) / radius;
      p.setY(i, p.getY(i) + Math.sin(a * waves + d * 4) * amp * d + Math.sin(a * (waves * 2)) * amp * .3 * d);
      const s = 1 + Math.sin(a * (waves + 3) + d * 2) * .04 * d; 
      p.setX(i, x * s); p.setZ(i, z * s);
    }
    g.computeVertexNormals();
    return mesh(g, mat(color, .6, .05));
  };

  const burger = new THREE.Group(), layers = [];
  const add = (o, y) => { o.userData.y = y; o.position.y = y; burger.add(o); layers.push(o); return o; };
  
  // Bottom bun with more detail
  add(lathe([[0, 0], [1.35, 0], [1.55, .15], [1.55, .38], [1.4, .48], [0, .5]], mat(0xd98a2b, .5)), -1.15);
  
  // Lettuce with glow
  const lettuce = wavy(1.68, .11, 13, .09, 0x58b12f);
  add(lettuce, -.56);
  
  // Juicy patty with better material
  const patty = wavy(1.52, .028, 7, .42, 0x5a2a14);
  patty.material.roughness = .7;
  add(patty, -.28);
  
  // Melted cheese with improved drip
  const cheese = mesh(new THREE.BoxGeometry(2.45, .08, 2.45, 32, 2, 32), mat(0xffc423, .3, .1));
  const cp = cheese.geometry.attributes.position;
  for (let i = 0; i < cp.count; i++) {                          // corners drip down
    const x = cp.getX(i), z = cp.getZ(i);
    const over = Math.max(0, Math.hypot(x, z) - 1.35);
    cp.setY(i, cp.getY(i) - over * over * 2.0 - Math.sin(over * 8) * .03);
  }
  cheese.geometry.computeVertexNormals(); cheese.rotation.y = .6; add(cheese, -.02);
  
  // Tomato slices with fresher look
  const tomatoes = new THREE.Group();
  [[-.6, .2], [.65, .35], [.05, -.65]].forEach(([x, z]) => {
    const t = mesh(new THREE.CylinderGeometry(.72, .72, .18, 48), mat(0xe2362b, .25, .05)); 
    t.position.set(x, 0, z); tomatoes.add(t);
  });
  add(tomatoes, .15);
  
  // Top lettuce
  add(wavy(1.55, .08, 11, .08, 0x76c442), .32);
  
  // Top bun with sesame seeds
  const top = new THREE.Group();
  top.add(lathe([[0, 0], [1.5, 0], [1.6, .15], [1.5, .48], [1.18, .8], [.65, 1.0], [0, 1.07]], mat(0xe39a35, .4)));
  const seed = new THREE.SphereGeometry(.06, 12, 10), seedMat = mat(0xfff1c9, .4, .1);
  const profile = r => r < .65 ? 1.07 - .07 * r / .65 : r < 1.18 ? 1.0 - .2 * (r - .65) / .53 : .8;
  for (let i = 0; i < 120; i++) {
    const r = 1.15 * Math.sqrt((i + .5) / 120), a = i * 2.39996;
    const s = mesh(seed, seedMat); s.scale.set(1.6, .65, .9);
    s.position.set(r * Math.cos(a), profile(r) + .018, r * Math.sin(a)); s.rotation.y = a; top.add(s);
  }
  add(top, .42);
  scene.add(burger);

  // Enhanced fries with better geometry
  const fries = new THREE.Group();
  const box = mesh(new THREE.CylinderGeometry(.64, .44, 1.15, 4, 1), mat(0xe5346b, .45)); 
  box.rotation.y = Math.PI / 4; fries.add(box);
  for (let i = 0; i < 28; i++) {
    const h = 1 + (i % 5) * .15;
    const f = mesh(new THREE.BoxGeometry(.12, h, .12, 1, 3), mat(0xffc94a, .5, .02));
    f.position.set((i % 7 - 3) * .13, .6 + (i % 4) * .07, (Math.floor(i / 7) - 1.5) * .18);
    f.rotation.set((i % 5 - 2) * .07, (i % 7) * .15, -(i % 7 - 3) * .1); 
    fries.add(f);
  }
  
  // Enhanced cup with straw
  const cup = new THREE.Group();
  cup.add(mesh(new THREE.CylinderGeometry(.56, .42, 1.55, 48), mat(0xfff6e0, .35, .05)));
  const band = mesh(new THREE.CylinderGeometry(.525, .475, .55, 48), mat(0xffb000, .35)); 
  cup.add(band);
  const lid = mesh(new THREE.CylinderGeometry(.62, .62, .14, 48), mat(0xe5346b, .3)); 
  lid.position.y = .82; cup.add(lid);
  const straw = mesh(new THREE.CylinderGeometry(.06, .06, 1.15, 16), mat(0x9fe3cf, .25, .1)); 
  straw.position.set(.13, 1.35, 0); straw.rotation.z = -.23; cup.add(straw);
  scene.add(fries, cup);

  // Particle system for sparkles
  const particles = new THREE.Group();
  const particleGeom = new THREE.SphereGeometry(.04, 8, 8);
  const particleMats = [
    mat(0xffb000, .2, .3),
    mat(0xe5346b, .2, .3),
    mat(0x9fe3cf, .2, .3)
  ];
  for (let i = 0; i < 80; i++) {
    const p = new THREE.Mesh(particleGeom, particleMats[i % 3]);
    p.userData.offset = Math.random() * Math.PI * 2;
    p.userData.radius = 2 + Math.random() * 4;
    p.userData.speed = .3 + Math.random() * .5;
    p.userData.ySpeed = .2 + Math.random() * .3;
    particles.add(p);
  }
  scene.add(particles);

  // Enhanced floor with gradient
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(5, 64), 
    new THREE.ShadowMaterial({ opacity: .4 })
  );
  floor.rotation.x = -Math.PI / 2; floor.position.y = -1.98; floor.receiveShadow = true; 
  scene.add(floor);

  let open = 0, target = 0, kick = 0, mx = 0, my = 0, drag = null, spin = 0;
  const btn = document.getElementById('explode');
  btn.onclick = () => { 
    target = target ? 0 : 1; 
    btn.textContent = target ? 'Close layers' : 'Open burger layers'; 
    if (still) frame(0); 
  };
  
  addEventListener('food:added', () => { kick = 1.2; });
  addEventListener('pointermove', e => {
    mx = e.clientX / innerWidth - .5; my = e.clientY / innerHeight - .5;
    if (drag !== null) { spin += (e.clientX - drag) * .012; drag = e.clientX; }
  });
  canvas.addEventListener('pointerdown', e => { drag = e.clientX; e.preventDefault(); });
  addEventListener('pointerup', () => { drag = null; });
  canvas.style.cursor = drag !== null ? 'grabbing' : 'grab';

  const resize = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); cam.aspect = w / h;
    cam.position.z = Math.max(9.6, 8.8 / cam.aspect); cam.updateProjectionMatrix();
    if (still) frame(0);
  };
  
  function frame(ms) {
    const t = ms / 1000;
    open += (target - open) * (still ? 1 : .09); kick *= .92;
    
    // Animate burger layers with bounce
    layers.forEach((l, i) => { 
      const bounce = Math.sin(kick * 16 + i * .8) * kick * .15;
      l.position.y = l.userData.y + (i - 3) * open * .45 + bounce; 
      l.rotation.y = Math.sin(t * .5 + i) * .05 * open;
    });
    
    burger.rotation.y = t * .4 + spin; 
    burger.position.y = Math.sin(t * 1.4) * .09;
    burger.scale.setScalar((1 - open * .18) * (1 + kick * .1));
    
    fries.position.set(-2.4 - open * .55, -.8 + Math.sin(t * 1.7 + 2) * .16, -.35); 
    fries.rotation.set(.11, t * .45, .15);
    fries.scale.setScalar(1 + kick * .06);
    
    cup.position.set(2.4 + open * .55, -.65 + Math.sin(t * 1.5 + 4) * .16, -.55); 
    cup.rotation.set(.06, -t * .45, -.13);
    cup.scale.setScalar(1 + kick * .06);
    
    // Animate particles in spiral
    particles.children.forEach((p, i) => {
      const offset = p.userData.offset + t * p.userData.speed;
      const radius = p.userData.radius;
      p.position.x = Math.cos(offset) * radius;
      p.position.z = Math.sin(offset) * radius;
      p.position.y = Math.sin(t * p.userData.ySpeed + i) * 1.5 + 1;
      p.scale.setScalar(.8 + Math.sin(t * 2 + i) * .3);
    });
    
    // Animate accent light
    accent.intensity = 1.5 + Math.sin(t * 1.3) * .4 + kick * .8;
    accent.position.x = Math.sin(t * .7) * 1.5;
    
    // Camera movement with parallax
    cam.position.x += (mx * 2.2 - cam.position.x) * .06; 
    cam.position.y += (2.4 - my * 1.6 - cam.position.y) * .06;
    if (still) cam.position.y = 2.4;
    cam.lookAt(0, .2, 0);
    
    renderer.render(scene, cam);
  }
  
  new ResizeObserver(resize).observe(canvas);
  resize();
  if (!still) renderer.setAnimationLoop(frame);
}
