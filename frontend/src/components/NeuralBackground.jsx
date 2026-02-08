import React, { useRef, useMemo, useEffect } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'

/* ── DNA-helix particle network ─────────────────────────────── */

const PARTICLE_COUNT = 2000
const CONNECTION_DISTANCE = 1.8
const HELIX_RADIUS = 4
const HELIX_SPEED = 0.08

function Particles({ color1 = '#00d4ff', color2 = '#a855f7', color3 = '#ec4899', mousePos }) {
  const meshRef = useRef()
  const linesRef = useRef()
  const timeRef = useRef(0)

  const { positions, velocities, colors, sizes } = useMemo(() => {
    const pos = new Float32Array(PARTICLE_COUNT * 3)
    const vel = new Float32Array(PARTICLE_COUNT * 3)
    const col = new Float32Array(PARTICLE_COUNT * 3)
    const siz = new Float32Array(PARTICLE_COUNT)

    const c1 = new THREE.Color(color1)
    const c2 = new THREE.Color(color2)
    const c3 = new THREE.Color(color3)
    const palette = [c1, c2, c3]

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      // Distribute in a cylinder with helix bias
      const angle = Math.random() * Math.PI * 2
      const r = Math.random() * 8
      const y = (Math.random() - 0.5) * 12

      pos[i * 3] = Math.cos(angle) * r
      pos[i * 3 + 1] = y
      pos[i * 3 + 2] = Math.sin(angle) * r + (Math.random() - 0.5) * 4

      vel[i * 3] = (Math.random() - 0.5) * 0.005
      vel[i * 3 + 1] = (Math.random() - 0.5) * 0.005
      vel[i * 3 + 2] = (Math.random() - 0.5) * 0.005

      const c = palette[Math.floor(Math.random() * palette.length)]
      col[i * 3] = c.r
      col[i * 3 + 1] = c.g
      col[i * 3 + 2] = c.b

      siz[i] = Math.random() * 2 + 0.5
    }
    return { positions: pos, velocities: vel, colors: col, sizes: siz }
  }, [color1, color2, color3])

  // Line connections
  const linePositions = useMemo(() => new Float32Array(PARTICLE_COUNT * 6 * 3), [])
  const lineColors = useMemo(() => new Float32Array(PARTICLE_COUNT * 6 * 3), [])

  useFrame((state, delta) => {
    if (!meshRef.current) return
    timeRef.current += delta

    const geo = meshRef.current.geometry
    const posAttr = geo.attributes.position
    const arr = posAttr.array
    const t = timeRef.current

    // Mouse influence
    const mx = mousePos.current ? mousePos.current.x * 5 : 0
    const my = mousePos.current ? mousePos.current.y * 3 : 0

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const i3 = i * 3

      // Helix motion
      const helixAngle = (i / PARTICLE_COUNT) * Math.PI * 6 + t * HELIX_SPEED
      const helixX = Math.cos(helixAngle) * 0.02
      const helixZ = Math.sin(helixAngle) * 0.02

      arr[i3] += velocities[i3] + helixX + (mx - arr[i3]) * 0.0003
      arr[i3 + 1] += velocities[i3 + 1] + (my - arr[i3 + 1]) * 0.0003
      arr[i3 + 2] += velocities[i3 + 2] + helixZ

      // Boundary wrap
      if (arr[i3] > 10) arr[i3] = -10
      if (arr[i3] < -10) arr[i3] = 10
      if (arr[i3 + 1] > 7) arr[i3 + 1] = -7
      if (arr[i3 + 1] < -7) arr[i3 + 1] = 7
      if (arr[i3 + 2] > 8) arr[i3 + 2] = -8
      if (arr[i3 + 2] < -8) arr[i3 + 2] = 8
    }
    posAttr.needsUpdate = true

    // Update connections
    if (linesRef.current) {
      const lineGeo = linesRef.current.geometry
      const lPos = lineGeo.attributes.position.array
      const lCol = lineGeo.attributes.color.array
      let lineIdx = 0
      const maxLines = PARTICLE_COUNT * 2

      for (let i = 0; i < Math.min(PARTICLE_COUNT, 400); i++) {
        for (let j = i + 1; j < Math.min(PARTICLE_COUNT, 400); j++) {
          if (lineIdx >= maxLines) break
          const dx = arr[i * 3] - arr[j * 3]
          const dy = arr[i * 3 + 1] - arr[j * 3 + 1]
          const dz = arr[i * 3 + 2] - arr[j * 3 + 2]
          const dist = Math.sqrt(dx * dx + dy * dy + dz * dz)

          if (dist < CONNECTION_DISTANCE) {
            const li = lineIdx * 6
            lPos[li] = arr[i * 3]
            lPos[li + 1] = arr[i * 3 + 1]
            lPos[li + 2] = arr[i * 3 + 2]
            lPos[li + 3] = arr[j * 3]
            lPos[li + 4] = arr[j * 3 + 1]
            lPos[li + 5] = arr[j * 3 + 2]

            const alpha = 1 - dist / CONNECTION_DISTANCE
            lCol[li] = alpha * 0.1
            lCol[li + 1] = alpha * 0.6
            lCol[li + 2] = alpha * 0.9
            lCol[li + 3] = alpha * 0.5
            lCol[li + 4] = alpha * 0.2
            lCol[li + 5] = alpha * 0.8
            lineIdx++
          }
        }
        if (lineIdx >= maxLines) break
      }

      // Zero out unused
      for (let i = lineIdx * 6; i < lPos.length; i++) {
        lPos[i] = 0
        lCol[i] = 0
      }
      lineGeo.attributes.position.needsUpdate = true
      lineGeo.attributes.color.needsUpdate = true
      lineGeo.setDrawRange(0, lineIdx * 2)
    }
  })

  return (
    <>
      <points ref={meshRef}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" count={PARTICLE_COUNT} array={positions} itemSize={3} />
          <bufferAttribute attach="attributes-color" count={PARTICLE_COUNT} array={colors} itemSize={3} />
          <bufferAttribute attach="attributes-size" count={PARTICLE_COUNT} array={sizes} itemSize={1} />
        </bufferGeometry>
        <pointsMaterial
          size={0.06}
          vertexColors
          transparent
          opacity={0.7}
          sizeAttenuation
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </points>

      <lineSegments ref={linesRef}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" count={PARTICLE_COUNT * 4} array={linePositions} itemSize={3} />
          <bufferAttribute attach="attributes-color" count={PARTICLE_COUNT * 4} array={lineColors} itemSize={3} />
        </bufferGeometry>
        <lineBasicMaterial vertexColors transparent opacity={0.15} blending={THREE.AdditiveBlending} depthWrite={false} />
      </lineSegments>
    </>
  )
}

/* ── Floating rings (atom/orbit aesthetic) ──────────────────── */

function FloatingRing({ radius, speed, tilt, color, thickness }) {
  const ref = useRef()
  useFrame((state) => {
    if (!ref.current) return
    ref.current.rotation.x = tilt + Math.sin(state.clock.elapsedTime * speed * 0.3) * 0.1
    ref.current.rotation.z = state.clock.elapsedTime * speed
  })

  return (
    <mesh ref={ref}>
      <torusGeometry args={[radius, thickness, 16, 100]} />
      <meshBasicMaterial color={color} transparent opacity={0.08} side={THREE.DoubleSide} />
    </mesh>
  )
}

/* ── Camera auto-drift ──────────────────────────────────────── */

function CameraDrift() {
  const { camera } = useThree()
  useFrame((state) => {
    const t = state.clock.elapsedTime
    camera.position.x = Math.sin(t * 0.05) * 0.5
    camera.position.y = Math.cos(t * 0.03) * 0.3
    camera.lookAt(0, 0, 0)
  })
  return null
}

/* ── Main exported component ────────────────────────────────── */

export default function NeuralBackground({ intensity = 'full' }) {
  const mousePos = useRef({ x: 0, y: 0 })

  useEffect(() => {
    function handleMouseMove(e) {
      mousePos.current = {
        x: (e.clientX / window.innerWidth) * 2 - 1,
        y: -(e.clientY / window.innerHeight) * 2 + 1,
      }
    }
    window.addEventListener('mousemove', handleMouseMove)
    return () => window.removeEventListener('mousemove', handleMouseMove)
  }, [])

  const dimmed = intensity === 'dimmed'

  return (
    <div className="absolute inset-0" style={{ opacity: dimmed ? 0.3 : 1, transition: 'opacity 1s' }}>
      <Canvas
        camera={{ position: [0, 0, 8], fov: 60 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        style={{ background: 'transparent' }}
      >
        <color attach="background" args={['#060609']} />
        <fog attach="fog" args={['#060609', 6, 18]} />
        <CameraDrift />
        <Particles mousePos={mousePos} />
        <FloatingRing radius={3.5} speed={0.15} tilt={0.8} color="#00d4ff" thickness={0.008} />
        <FloatingRing radius={4.5} speed={-0.1} tilt={1.2} color="#a855f7" thickness={0.006} />
        <FloatingRing radius={5.5} speed={0.08} tilt={0.4} color="#ec4899" thickness={0.005} />
        <ambientLight intensity={0.1} />
      </Canvas>
    </div>
  )
}
