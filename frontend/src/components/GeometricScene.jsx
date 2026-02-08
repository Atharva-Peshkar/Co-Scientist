import React, { useRef, useMemo, useEffect, useState } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { EffectComposer, Bloom, ChromaticAberration } from '@react-three/postprocessing'
import * as THREE from 'three'

/*
  THE BRAIN — A morphing wireframe icosahedron with:
  - Custom vertex displacement (layered FBM noise)
  - Iridescent color shifting based on surface normal + view angle
  - Bloom post-processing for soft glow
  - Chromatic aberration for that premium lens feel
  - Orbital rings with traveling energy dots
  - Mouse-reactive parallax camera
  - Smooth breathing animation
  - Grid floor for spatial grounding
*/

/* ── Layered noise for organic displacement ── */
function fbm(x, y, z, t) {
  let v = 0
  v += 0.50 * Math.sin(x * 1.0 + t * 0.35 + y * 0.7) * Math.cos(z * 0.9 + t * 0.45)
  v += 0.25 * Math.sin(x * 2.1 - t * 0.55 + z * 1.3) * Math.cos(y * 1.8 + t * 0.65)
  v += 0.12 * Math.sin(x * 4.3 + t * 0.80) * Math.cos(y * 3.7 - t * 0.4)
  v += 0.06 * Math.sin(x * 8.1 - t * 1.10) * Math.cos(z * 7.3 + t * 0.9)
  return v
}

/* ── Iridescent Shader Material ── */
const IridescentMaterial = {
  uniforms: {
    uTime: { value: 0 },
    uColor1: { value: new THREE.Color('#3b82f6') },  // blue
    uColor2: { value: new THREE.Color('#8b5cf6') },  // violet
    uColor3: { value: new THREE.Color('#06b6d4') },  // cyan
    uOpacity: { value: 0.18 },
  },
  vertexShader: `
    varying vec3 vNormal;
    varying vec3 vViewDir;
    varying float vFresnel;

    void main() {
      vNormal = normalize(normalMatrix * normal);
      vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
      vViewDir = normalize(-mvPosition.xyz);
      vFresnel = 1.0 - abs(dot(vNormal, vViewDir));
      gl_Position = projectionMatrix * mvPosition;
    }
  `,
  fragmentShader: `
    uniform float uTime;
    uniform vec3 uColor1;
    uniform vec3 uColor2;
    uniform vec3 uColor3;
    uniform float uOpacity;

    varying vec3 vNormal;
    varying vec3 vViewDir;
    varying float vFresnel;

    void main() {
      // Iridescent color based on viewing angle + normal
      float angle = dot(vNormal, vec3(0.0, 1.0, 0.0)) * 0.5 + 0.5;
      float shift = vFresnel * 2.0 + uTime * 0.1;

      vec3 color = mix(uColor1, uColor2, sin(shift * 3.14) * 0.5 + 0.5);
      color = mix(color, uColor3, sin(shift * 2.0 + 1.5) * 0.5 + 0.5);

      // Fresnel glow — edges glow brighter
      float fresnel = pow(vFresnel, 2.5);
      color += fresnel * 0.4;

      // Slight pulsing
      float pulse = sin(uTime * 0.8) * 0.05 + 0.95;

      gl_FragColor = vec4(color * pulse, uOpacity * (0.5 + fresnel * 0.5));
    }
  `,
}

/* ── Main morphing form ── */
function MorphingBrain({ mouseRef, dimmed }) {
  const groupRef = useRef()
  const wireRef = useRef()
  const solidRef = useRef()
  const shaderRef = useRef()

  const geo = useMemo(() => {
    const g = new THREE.IcosahedronGeometry(2.0, 5)
    g.userData.original = new Float32Array(g.attributes.position.array)
    // Need normals for iridescent shader
    g.computeVertexNormals()
    return g
  }, [])

  const shaderMat = useMemo(() => {
    return new THREE.ShaderMaterial({
      ...IridescentMaterial,
      uniforms: {
        uTime: { value: 0 },
        uColor1: { value: new THREE.Color('#3b82f6') },
        uColor2: { value: new THREE.Color('#8b5cf6') },
        uColor3: { value: new THREE.Color('#06b6d4') },
        uOpacity: { value: 0.18 },
      },
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
    })
  }, [])

  useFrame((state) => {
    const t = state.clock.elapsedTime
    const pos = geo.attributes.position.array
    const orig = geo.userData.original

    // Morph vertices with breathing + noise
    const breathe = Math.sin(t * 0.5) * 0.08
    for (let i = 0; i < pos.length; i += 3) {
      const ox = orig[i], oy = orig[i + 1], oz = orig[i + 2]
      const len = Math.sqrt(ox * ox + oy * oy + oz * oz)
      const nx = ox / len, ny = oy / len, nz = oz / len

      const noise = fbm(ox * 0.8, oy * 0.8, oz * 0.8, t * 0.6)
      const spike = Math.max(0, Math.sin(t * 0.3 + ox * 2 + oy * 3) * 0.15 - 0.05)
      const displacement = noise * 0.3 + breathe + spike

      pos[i] = ox * (1 + displacement)
      pos[i + 1] = oy * (1 + displacement)
      pos[i + 2] = oz * (1 + displacement)
    }
    geo.attributes.position.needsUpdate = true
    geo.computeVertexNormals()

    // Update shader time
    shaderMat.uniforms.uTime.value = t

    // Slow rotation + mouse parallax
    if (groupRef.current) {
      const mx = mouseRef.current.x
      const my = mouseRef.current.y
      groupRef.current.rotation.y += 0.0015
      groupRef.current.rotation.x += 0.0005
      groupRef.current.rotation.y += mx * 0.0003
      groupRef.current.rotation.x += my * 0.0002
    }
  })

  return (
    <group ref={groupRef}>
      {/* Iridescent solid faces */}
      <mesh geometry={geo} material={shaderMat} ref={solidRef} />

      {/* Wireframe overlay */}
      <mesh geometry={geo} ref={wireRef}>
        <meshBasicMaterial
          color="#60a5fa"
          wireframe
          transparent
          opacity={dimmed ? 0.04 : 0.09}
          depthWrite={false}
        />
      </mesh>

      {/* Inner glow core */}
      <mesh>
        <icosahedronGeometry args={[1.2, 3]} />
        <meshBasicMaterial
          color="#3b82f6"
          transparent
          opacity={0.025}
          depthWrite={false}
          wireframe
        />
      </mesh>

      {/* Tiny bright core */}
      <mesh>
        <sphereGeometry args={[0.15, 16, 16]} />
        <meshBasicMaterial color="#93c5fd" transparent opacity={0.3} />
      </mesh>
    </group>
  )
}

/* ── Orbiting Ring ── */
function Ring({ radius, speed, tiltX, tiltY, color, thick = 0.005 }) {
  const ref = useRef()
  useFrame(({ clock }) => {
    if (!ref.current) return
    ref.current.rotation.x = tiltX
    ref.current.rotation.y = tiltY + clock.elapsedTime * speed
    ref.current.rotation.z = clock.elapsedTime * speed * 0.4
  })
  return (
    <mesh ref={ref}>
      <torusGeometry args={[radius, thick, 16, 128]} />
      <meshBasicMaterial color={color} transparent opacity={0.06} />
    </mesh>
  )
}

/* ── Energy dot traveling on orbit ── */
function EnergyDot({ radius, speed, tiltX, tiltY, offset, color, size = 0.025 }) {
  const ref = useRef()
  useFrame(({ clock }) => {
    if (!ref.current) return
    const t = clock.elapsedTime * speed + offset
    const x = Math.cos(t) * radius
    const y = Math.sin(t) * radius * Math.sin(tiltX)
    const z = Math.sin(t) * radius * Math.cos(tiltX)
    ref.current.position.set(x, y, z)
  })
  return (
    <mesh ref={ref}>
      <sphereGeometry args={[size, 8, 8]} />
      <meshBasicMaterial color={color} transparent opacity={0.6} />
    </mesh>
  )
}

/* ── Floating data points (tiny cubes that drift slowly) ── */
function FloatingCubes({ count = 20 }) {
  const ref = useRef()
  const data = useMemo(() => {
    const arr = []
    for (let i = 0; i < count; i++) {
      arr.push({
        pos: [(Math.random() - 0.5) * 12, (Math.random() - 0.5) * 8, (Math.random() - 0.5) * 8],
        speed: Math.random() * 0.3 + 0.1,
        phase: Math.random() * Math.PI * 2,
        scale: Math.random() * 0.03 + 0.01,
      })
    }
    return arr
  }, [count])

  return (
    <group ref={ref}>
      {data.map((d, i) => (
        <FloatingCube key={i} data={d} />
      ))}
    </group>
  )
}

function FloatingCube({ data }) {
  const ref = useRef()
  useFrame(({ clock }) => {
    if (!ref.current) return
    const t = clock.elapsedTime
    ref.current.position.y = data.pos[1] + Math.sin(t * data.speed + data.phase) * 0.5
    ref.current.rotation.x = t * data.speed * 0.5
    ref.current.rotation.z = t * data.speed * 0.3
  })
  return (
    <mesh ref={ref} position={data.pos}>
      <boxGeometry args={[data.scale, data.scale, data.scale]} />
      <meshBasicMaterial color="#60a5fa" transparent opacity={0.15} />
    </mesh>
  )
}

/* ── Camera rig ── */
function CameraRig({ mouseRef }) {
  const { camera } = useThree()
  useFrame(() => {
    const mx = mouseRef.current.x
    const my = mouseRef.current.y
    camera.position.x += (mx * 1.2 - camera.position.x) * 0.015
    camera.position.y += (my * 0.6 + 0.3 - camera.position.y) * 0.015
    camera.lookAt(0, 0, 0)
  })
  return null
}

/* ── Main Export ── */
export default function GeometricScene({ dimmed = false }) {
  const mouseRef = useRef({ x: 0, y: 0 })

  useEffect(() => {
    function onMove(e) {
      mouseRef.current = {
        x: (e.clientX / window.innerWidth) * 2 - 1,
        y: -(e.clientY / window.innerHeight) * 2 + 1,
      }
    }
    window.addEventListener('mousemove', onMove)
    return () => window.removeEventListener('mousemove', onMove)
  }, [])

  return (
    <div
      className="absolute inset-0 transition-opacity duration-1000"
      style={{ opacity: dimmed ? 0.2 : 1, zIndex: 0 }}
    >
      <Canvas
        camera={{ position: [0, 0.3, 5.5], fov: 45 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        style={{ background: 'transparent' }}
      >
        <fog attach="fog" args={['#09090b', 4, 14]} />
        <CameraRig mouseRef={mouseRef} />

        {/* The brain */}
        <MorphingBrain mouseRef={mouseRef} dimmed={dimmed} />

        {/* Orbital system */}
        <Ring radius={3.0} speed={0.07} tiltX={1.1} tiltY={0} color="#3b82f6" />
        <Ring radius={3.6} speed={-0.04} tiltX={0.5} tiltY={0.8} color="#8b5cf6" thick={0.004} />
        <Ring radius={4.2} speed={0.025} tiltX={1.8} tiltY={0.3} color="#6366f1" thick={0.003} />

        <EnergyDot radius={3.0} speed={0.35} tiltX={1.1} tiltY={0} offset={0} color="#60a5fa" />
        <EnergyDot radius={3.0} speed={0.35} tiltX={1.1} tiltY={0} offset={Math.PI} color="#60a5fa" size={0.018} />
        <EnergyDot radius={3.6} speed={-0.2} tiltX={0.5} tiltY={0.8} offset={1.2} color="#a78bfa" />
        <EnergyDot radius={4.2} speed={0.12} tiltX={1.8} tiltY={0.3} offset={2.5} color="#818cf8" size={0.02} />

        {/* Floating data cubes */}
        <FloatingCubes count={25} />

        {/* Subtle grid */}
        <gridHelper
          args={[30, 40, '#18182b', '#18182b']}
          position={[0, -3.2, 0]}
          material-opacity={0.03}
          material-transparent={true}
        />

        {/* Post-processing */}
        <EffectComposer>
          <Bloom
            intensity={0.8}
            luminanceThreshold={0.2}
            luminanceSmoothing={0.9}
            radius={0.8}
          />
          <ChromaticAberration offset={[0.0005, 0.0005]} />
        </EffectComposer>
      </Canvas>
    </div>
  )
}
