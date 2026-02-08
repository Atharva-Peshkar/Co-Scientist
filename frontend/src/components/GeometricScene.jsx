import React, { useRef, useMemo, useEffect } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'

/*
  A morphing wireframe icosahedron — the "brain" of Co-Scientist.
  Vertices displace with layered sine waves creating an organic, breathing form.
  Mouse tilts the view. Rings orbit the form. Everything is mathematical and elegant.
*/

/* ── Simplex-like noise via layered sine ── */
function fbm(x, y, z, t) {
  let v = 0
  v += 0.5 * Math.sin(x * 1.0 + t * 0.4) * Math.cos(y * 1.1 + t * 0.3) * Math.sin(z * 0.9 + t * 0.5)
  v += 0.25 * Math.sin(x * 2.1 - t * 0.6) * Math.cos(y * 1.9 + t * 0.7) * Math.sin(z * 2.3 - t * 0.4)
  v += 0.125 * Math.sin(x * 4.3 + t * 0.9) * Math.cos(y * 3.7 - t * 0.5) * Math.sin(z * 4.1 + t * 0.8)
  return v
}

/* ── Morphing Icosahedron ── */
function MorphingSphere({ mouseRef }) {
  const meshRef = useRef()
  const wireRef = useRef()

  const geo = useMemo(() => {
    const g = new THREE.IcosahedronGeometry(2.2, 5)
    // Store original positions
    const pos = g.attributes.position.array
    g.userData.original = new Float32Array(pos)
    return g
  }, [])

  useFrame((state) => {
    const t = state.clock.elapsedTime * 0.6
    const pos = geo.attributes.position.array
    const orig = geo.userData.original

    // Morph vertices
    for (let i = 0; i < pos.length; i += 3) {
      const ox = orig[i], oy = orig[i + 1], oz = orig[i + 2]
      const len = Math.sqrt(ox * ox + oy * oy + oz * oz)
      const nx = ox / len, ny = oy / len, nz = oz / len

      const displacement = fbm(ox, oy, oz, t) * 0.35
      const scale = 1 + displacement

      pos[i] = ox * scale
      pos[i + 1] = oy * scale
      pos[i + 2] = oz * scale
    }
    geo.attributes.position.needsUpdate = true
    geo.computeVertexNormals()

    // Slow rotation + mouse influence
    if (meshRef.current) {
      const mx = mouseRef.current.x * 0.3
      const my = mouseRef.current.y * 0.2
      meshRef.current.rotation.x += 0.001 + my * 0.0005
      meshRef.current.rotation.y += 0.002 + mx * 0.0005
    }
  })

  return (
    <group ref={meshRef}>
      {/* Solid faces — very subtle fill */}
      <mesh geometry={geo}>
        <meshBasicMaterial
          color="#3b82f6"
          transparent
          opacity={0.015}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>

      {/* Wireframe — the star of the show */}
      <mesh geometry={geo} ref={wireRef}>
        <meshBasicMaterial
          color="#60a5fa"
          wireframe
          transparent
          opacity={0.12}
          depthWrite={false}
        />
      </mesh>

      {/* Inner glow sphere */}
      <mesh>
        <sphereGeometry args={[1.4, 32, 32]} />
        <meshBasicMaterial
          color="#3b82f6"
          transparent
          opacity={0.02}
          depthWrite={false}
        />
      </mesh>
    </group>
  )
}

/* ── Orbiting Ring ── */
function OrbitRing({ radius, speed, tilt, color, thickness = 0.006 }) {
  const ref = useRef()
  useFrame((state) => {
    if (!ref.current) return
    const t = state.clock.elapsedTime
    ref.current.rotation.x = tilt
    ref.current.rotation.z = t * speed
    ref.current.rotation.y = t * speed * 0.3
  })

  return (
    <mesh ref={ref}>
      <torusGeometry args={[radius, thickness, 16, 128]} />
      <meshBasicMaterial color={color} transparent opacity={0.08} />
    </mesh>
  )
}

/* ── Floating small spheres on orbit paths ── */
function OrbitDot({ radius, speed, tilt, offset, color }) {
  const ref = useRef()
  useFrame((state) => {
    if (!ref.current) return
    const t = state.clock.elapsedTime * speed + offset
    ref.current.position.x = Math.cos(t) * radius
    ref.current.position.y = Math.sin(t) * radius * Math.sin(tilt)
    ref.current.position.z = Math.sin(t) * radius * Math.cos(tilt)
  })

  return (
    <mesh ref={ref}>
      <sphereGeometry args={[0.03, 8, 8]} />
      <meshBasicMaterial color={color} transparent opacity={0.5} />
    </mesh>
  )
}

/* ── Subtle grid plane beneath ── */
function GridFloor() {
  return (
    <gridHelper
      args={[30, 30, '#1e1e2e', '#1e1e2e']}
      position={[0, -3.5, 0]}
      rotation={[0, 0, 0]}
      material-opacity={0.04}
      material-transparent={true}
    />
  )
}

/* ── Camera controller ── */
function CameraRig({ mouseRef }) {
  const { camera } = useThree()
  useFrame(() => {
    const mx = mouseRef.current.x
    const my = mouseRef.current.y
    camera.position.x += (mx * 1.5 - camera.position.x) * 0.02
    camera.position.y += (my * 0.8 + 0.5 - camera.position.y) * 0.02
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
      style={{ opacity: dimmed ? 0.25 : 1 }}
    >
      <Canvas
        camera={{ position: [0, 0.5, 6], fov: 45 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
      >
        <color attach="background" args={['#09090b']} />
        <fog attach="fog" args={['#09090b', 5, 15]} />

        <CameraRig mouseRef={mouseRef} />

        {/* The morphing brain */}
        <MorphingSphere mouseRef={mouseRef} />

        {/* Orbital rings */}
        <OrbitRing radius={3.2} speed={0.08} tilt={1.2} color="#3b82f6" />
        <OrbitRing radius={3.8} speed={-0.05} tilt={0.6} color="#8b5cf6" thickness={0.004} />
        <OrbitRing radius={4.4} speed={0.03} tilt={2.0} color="#6366f1" thickness={0.003} />

        {/* Dots traveling along orbits */}
        <OrbitDot radius={3.2} speed={0.4} tilt={1.2} offset={0} color="#60a5fa" />
        <OrbitDot radius={3.2} speed={0.4} tilt={1.2} offset={Math.PI} color="#60a5fa" />
        <OrbitDot radius={3.8} speed={-0.25} tilt={0.6} offset={1.5} color="#a78bfa" />
        <OrbitDot radius={4.4} speed={0.15} tilt={2.0} offset={0.8} color="#818cf8" />

        {/* Subtle grid floor */}
        <GridFloor />

        <ambientLight intensity={0.1} />
      </Canvas>
    </div>
  )
}
