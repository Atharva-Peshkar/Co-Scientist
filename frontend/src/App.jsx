import React, { useState, useEffect, useRef, useCallback, useMemo, lazy, Suspense } from 'react'
import {
  ArrowRight, Square, Download, Clock, Zap, DollarSign,
  BookOpen, Search, Brain, Beaker, Play, BarChart3, Scale,
  Image, FileText, Package, Printer, Lightbulb, Swords,
  MessageSquare, Target, RefreshCw, Send, X, Check,
  ChevronDown, ChevronUp, ExternalLink, Plus,
  Cpu, Server, Wifi, WifiOff, Lock,
} from 'lucide-react'

import { auth, googleProvider, signInWithPopup, signOut, onAuthStateChanged } from './firebase.js'

const GeometricScene = lazy(() => import('./components/GeometricScene.jsx'))

const WS_URL = (window.location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + window.location.host + '/ws/logs/'
const LOG_MAX = 2000

const NODES = [
  { id: 'literature_ingestion', label: 'Literature', icon: BookOpen },
  { id: 'gap_mining', label: 'Gap Mining', icon: Search },
  { id: 'hypothesis_generation', label: 'Research Ideas', icon: Brain },
  { id: 'experiment_design', label: 'Design', icon: Beaker },
  { id: 'experiment_execution', label: 'Execution', icon: Play },
  { id: 'statistical_analysis', label: 'Statistics', icon: BarChart3 },
  { id: 'verdict_analysis', label: 'Verdict', icon: Scale },
  { id: 'visualization', label: 'Figures', icon: Image },
  { id: 'paper_writing', label: 'Paper', icon: FileText },
  { id: 'reproducibility', label: 'Reproduce', icon: Package },
  { id: 'compiling', label: 'Compile', icon: Printer },
]

const PHASE_MAP = {
  ingest: 'literature_ingestion', mine_gaps: 'gap_mining',
  supervisor_loop: 'hypothesis_generation', generate: 'hypothesis_generation',
  reflect: 'hypothesis_generation', rank: 'hypothesis_generation',
  evolve: 'hypothesis_generation', meta_review: 'hypothesis_generation',
  experiment_design: 'experiment_design', adaptive_execute: 'experiment_execution',
  statistical_analysis: 'statistical_analysis', verdict_tribunal: 'verdict_analysis',
  visualization: 'visualization', multi_pass_paper: 'paper_writing',
  reproducibility_package: 'reproducibility', compile_pdf_remote: 'compiling',
}

const EXAMPLES = [
  'Investigate whether lightweight channel-attention mechanisms improve accuracy on CIFAR-10 under 200K parameters',
  'Design self-supervised pre-training objectives for protein structure prediction that outperform contrastive methods',
  'Analyze if mixture-of-experts can match dense transformer performance with 10x fewer inference FLOPs',
  'Develop a curriculum learning approach for sim-to-real transfer in robotic manipulation tasks',
]

const GPU_TYPES = [
  { id: 'gpu_1x_h100_sxm5', label: 'H100 80GB', vram: '80 GB', price: '$2.49/hr', locked: false },
  { id: 'gpu_1x_gh200', label: 'GH200 96GB', vram: '96 GB', price: '$2.69/hr', locked: false },
  { id: 'gpu_1x_a100_sxm4', label: 'A100 80GB', vram: '80 GB', price: '$1.29/hr', locked: false },
  { id: 'gpu_1x_a10', label: 'A10 24GB', vram: '24 GB', price: '$0.75/hr', locked: false },
  { id: 'gpu_1x_a6000', label: 'A6000 48GB', vram: '48 GB', price: '$0.80/hr', locked: false },
  { id: 'gpu_8x_h100_sxm5', label: '8x H100 80GB', vram: '640 GB', price: '$23.92/hr', locked: true },
  { id: 'gpu_8x_a100_80gb_sxm4', label: '8x A100 80GB', vram: '640 GB', price: '$10.32/hr', locked: true },
]

// Friendly names for Lambda instance type IDs shown in running instances
const INSTANCE_NAME_MAP = {
  'gpu_1x_h100_sxm5': 'H100 80GB',
  'gpu_1x_gh200': 'GH200 96GB',
  'gpu_8x_h100_sxm5': '8x H100 80GB',
  'gpu_1x_a100_sxm4': 'A100 80GB',
  'gpu_8x_a100_80gb_sxm4': '8x A100 80GB',
  'gpu_1x_a10': 'A10 24GB',
  'gpu_1x_a6000': 'A6000 48GB',
  'gpu_8x_b200_sxm6': '8x B200 192GB',
  'gpu_1x_b200_sxm6': 'B200 192GB',
}
function friendlyGpuName(raw) {
  if (!raw) return 'Unknown'
  return INSTANCE_NAME_MAP[raw] || raw.replace(/^gpu_/, '').replace(/_/g, ' ').toUpperCase()
}

const GPU_TIME_ESTIMATES = {
  gpu_1x_h100_sxm5: '~1.5 hrs',
  gpu_1x_gh200: '~1.5 hrs',
  gpu_8x_h100_sxm5: '~1 hr',
  gpu_1x_a100_sxm4: '~2 hrs',
  gpu_8x_a100_80gb_sxm4: '~1.5 hrs',
  gpu_1x_a10: '~3 hrs',
  gpu_1x_a6000: '~2.5 hrs',
}

const PHASE_DESCRIPTIONS = {
  literature_ingestion: 'Searching academic databases for relevant papers...',
  gap_mining: 'Analyzing literature for unexplored research directions...',
  hypothesis_generation: 'Generating and evaluating research ideas...',
  experiment_design: 'Designing experiments to test top ideas...',
  experiment_execution: 'Running experiments on GPU...',
  statistical_analysis: 'Analyzing experimental results...',
  verdict_analysis: 'Evaluating evidence and forming conclusions...',
  visualization: 'Generating figures and visualizations...',
  paper_writing: 'Writing the research paper...',
  reproducibility: 'Building reproducibility package...',
  compiling: 'Compiling LaTeX to PDF...',
  complete: 'Pipeline finished successfully.',
}

function classifyLog(msg) {
  if (!msg) return null
  if (/HTTP Request:|httpx|httpcore/i.test(msg)) return null
  if (/Semantic Scholar.*warning|rate.?limit|retry/i.test(msg)) return null
  if (/DEBUG|TRACE|urllib3|connectionpool/i.test(msg)) return null
  if (/^Retrying|^Waiting|^Sleeping/i.test(msg)) return null
  if (/Phase:/i.test(msg)) return { type: 'phase', label: msg.replace(/^Phase:\s*/, '').replace(/_/g, ' '), color: 'blue' }
  if (/Found (\d+) papers?|Fetched (\d+) results?|Retrieved (\d+)/i.test(msg)) return { type: 'papers', label: msg, color: 'blue' }
  if (/(?:Generated|Parsed) (\d+) hypotheses/i.test(msg)) return { type: 'ideas', label: msg, color: 'amber' }
  if (/Match:.*vs/i.test(msg)) return { type: 'comparison', label: msg, color: 'violet' }
  if (/experiment|running.*GPU|adaptive.*execute/i.test(msg)) return { type: 'experiment', label: msg, color: 'emerald' }
  if (/paper|writing|compil|LaTeX/i.test(msg)) return { type: 'paper', label: msg, color: 'cyan' }
  if (/error/i.test(msg)) return { type: 'error', label: msg, color: 'red' }
  if (/complete|success|finish/i.test(msg)) return { type: 'success', label: msg, color: 'emerald' }
  if (/gap|mining|unexplored/i.test(msg)) return { type: 'gap', label: msg, color: 'purple' }
  if (/rank|score|evaluat/i.test(msg)) return { type: 'rank', label: msg, color: 'amber' }
  if (/Connected|Launching|Reconnecting/i.test(msg)) return { type: 'system', label: msg, color: 'violet' }
  if (msg.length > 20) return { type: 'info', label: msg, color: 'zinc' }
  return null
}

/* ═══ APP ═══ */

export default function App() {
  const [view, setView] = useState('idle')
  const [runId, setRunId] = useState(null)
  const [goal, setGoal] = useState('')
  const [logs, setLogs] = useState([])
  const [phase, setPhase] = useState(null)
  const [progress, setProgress] = useState(0)
  const [hyps, setHyps] = useState([])
  const [comparisons, setComparisons] = useState([])
  const [done, setDone] = useState(new Set())
  const [elapsed, setElapsed] = useState(0)
  const [cost, setCost] = useState(0)
  const [calls, setCalls] = useState(0)
  const [paper, setPaper] = useState(false)
  const [intervene, setIntervene] = useState(null)
  const [novelty, setNovelty] = useState(50)
  const [attachedPapers, setAttachedPapers] = useState([])
  const [showCompute, setShowCompute] = useState(false)
  const [selectedGpu, setSelectedGpu] = useState('gpu_1x_h100_sxm5')
  const [gpuAvailability, setGpuAvailability] = useState(null)
  const [selectedInstance, setSelectedInstance] = useState(null)
  const [runningInstances, setRunningInstances] = useState([])
  const [wsStatus, setWsStatus] = useState('disconnected')
  const [user, setUser] = useState(null)
  const [authToken, setAuthToken] = useState(null)
  const [foundPapers, setFoundPapers] = useState([])
  const [expandedIdea, setExpandedIdea] = useState(null)

  const ws = useRef(null)
  const timer = useRef(null)
  const t0 = useRef(null)
  const prev = useRef(null)
  const logEnd = useRef(null)
  const reconnectTimer = useRef(null)
  const reconnectRunId = useRef(null)

  // Firebase Auth listener
  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, async (firebaseUser) => {
      if (firebaseUser) {
        const token = await firebaseUser.getIdToken()
        setAuthToken(token)
        setUser({
          email: firebaseUser.email,
          name: firebaseUser.displayName,
          picture: firebaseUser.photoURL,
        })
      } else {
        setAuthToken(null)
        setUser(null)
      }
    })
    return () => unsubscribe()
  }, [])

  function handleGoogleLogin() {
    signInWithPopup(auth, googleProvider).catch(err => console.error('Login failed:', err))
  }

  function handleSignOut() {
    signOut(auth)
  }

  const authHeaders = useMemo(() => {
    if (!authToken) return {}
    return { 'Authorization': 'Bearer ' + authToken }
  }, [authToken])

  const addLog = useCallback((lv, msg) => {
    setLogs(p => {
      const n = [...p, { id: Date.now() + Math.random(), ts: new Date(), lv, msg }]
      return n.length > LOG_MAX ? n.slice(-LOG_MAX) : n
    })
  }, [])

  const parse = useCallback((msg) => {
    if (!msg) return
    const gm = msg.match(/(?:Generated|Parsed) (\d+) hypotheses/)
    if (gm) {
      const c = parseInt(gm[1])
      setHyps(p => {
        const a = []
        for (let i = 0; i < c; i++) a.push({ id: `h${Date.now()}${i}`, title: `Research Idea ${p.length + i + 1}`, mu: 25, sigma: 8.333, status: 'pending' })
        return [...p, ...a]
      })
    }
    const mm = msg.match(/Match: (.{1,40}) vs (.{1,40})/)
    if (mm) setComparisons(p => [...p, { a: mm[1].trim(), b: mm[2].trim() }])
    if (msg.includes('HTTP Request: POST')) {
      setCalls(p => p + 1)
      setCost(p => p + 0.003)
    }
    const paperMatch = msg.match(/(?:Title|Paper|Found):\s*["']?(.{10,120})["']?/i)
    if (paperMatch) {
      const title = paperMatch[1].replace(/["']+$/, '').trim()
      if (title.length > 10) {
        setFoundPapers(p => {
          if (p.some(pp => pp.title === title)) return p
          return [...p, { id: `p${Date.now()}${Math.random()}`, title, ts: new Date() }]
        })
      }
    }
    const bulkPaperMatch = msg.match(/Found (\d+) papers?/i)
    if (bulkPaperMatch) {
      const count = parseInt(bulkPaperMatch[1])
      setFoundPapers(p => {
        if (p.length >= count) return p
        const newPapers = []
        for (let i = p.length; i < Math.min(count, p.length + 10); i++) {
          newPapers.push({ id: `bp${Date.now()}${i}`, title: `Paper ${i + 1} (loading...)`, ts: new Date(), placeholder: true })
        }
        return [...p, ...newPapers]
      })
    }
  }, [])

  const onMsg = useCallback((data) => {
    const mapped = data.phase ? (PHASE_MAP[data.phase] || data.phase) : null
    if (data.type === 'phase' || data.type === 'log') {
      if (mapped) {
        if (prev.current && prev.current !== mapped) setDone(p => new Set([...p, prev.current]))
        prev.current = mapped
        setPhase(mapped)
      }
      if (typeof data.progress === 'number') setProgress(data.progress)
      if (data.type === 'log') {
        addLog(data.level || 'info', data.message)
        parse(data.message || '')
      } else {
        addLog('phase', `Phase: ${mapped}`)
      }
    } else if (data.type === 'complete') {
      reconnectRunId.current = null
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      setView('complete')
      setPhase('complete')
      setProgress(1)
      setPaper(true)
      clearInterval(timer.current)
      setDone(new Set(NODES.map(n => n.id)))
      addLog('success', 'Pipeline complete.')
    } else if (data.type === 'error') {
      addLog('error', data.message)
    }
  }, [addLog, parse])

  const connect = useCallback((id) => {
    if (ws.current) ws.current.close()
    if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
    reconnectRunId.current = id
    setWsStatus('connecting')
    const s = new WebSocket(WS_URL + id)
    s.onopen = () => {
      setWsStatus('connected')
      addLog('system', 'Connected.')
    }
    s.onmessage = (e) => onMsg(JSON.parse(e.data))
    s.onerror = () => {
      setWsStatus('disconnected')
      addLog('error', 'Connection error.')
    }
    s.onclose = () => {
      ws.current = null
      setWsStatus('disconnected')
      if (reconnectRunId.current) {
        setWsStatus('connecting')
        addLog('system', 'Reconnecting in 3s...')
        reconnectTimer.current = setTimeout(() => {
          if (reconnectRunId.current) connect(reconnectRunId.current)
        }, 3000)
      }
    }
    ws.current = s
  }, [addLog, onMsg])

  async function launch() {
    if (!goal.trim()) return
    setLogs([]); setHyps([]); setComparisons([]); setCalls(0); setCost(0); setPaper(false)
    setPhase(null); setProgress(0); setDone(new Set()); prev.current = null
    setFoundPapers([]); setExpandedIdea(null)
    setView('running')
    t0.current = Date.now()
    setElapsed(0)
    timer.current = setInterval(() => setElapsed(Math.floor((Date.now() - t0.current) / 1000)), 1000)
    addLog('system', 'Launching pipeline...')
    try {
      const body = {
        goal: goal.trim(),
        options: {
          novelty_weight: novelty / 100,
          attached_papers: attachedPapers.map(f => f.name),
        },
      }
      if (selectedInstance) {
        body.options.reuse_instance = selectedInstance.id
      } else {
        body.options.gpu = selectedGpu
      }
      const r = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders },
        body: JSON.stringify(body),
      })
      if (!r.ok) {
        if (r.status === 400) throw new Error('Bad input: check your research goal and options.')
        if (r.status === 429) throw new Error('Rate limited: too many requests. Please wait before retrying.')
        if (r.status >= 500) throw new Error('Server error: the backend is experiencing issues. Try again later.')
        throw new Error(`Request failed (${r.status})`)
      }
      const d = await r.json()
      if (!d.run_id) throw new Error(d.error || 'Failed')
      setRunId(d.run_id)
      connect(d.run_id)
    } catch (e) {
      setView('idle'); clearInterval(timer.current); addLog('error', e.message)
    }
  }

  function stop() {
    reconnectRunId.current = null
    if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
    if (runId) fetch(`/api/run/${runId}`, { method: 'DELETE', headers: { ...authHeaders } }).catch(() => {})
    if (ws.current) ws.current.close()
    clearInterval(timer.current)
    setView('idle')
    setWsStatus('disconnected')
    addLog('warning', 'Stopped.')
  }

  useEffect(() => {
    if (logEnd.current) logEnd.current.scrollIntoView({ behavior: 'smooth' })
  }, [logs])

  useEffect(() => {
    if (view === 'running') {
      const handler = (e) => {
        const msg = 'A research pipeline is still running. Are you sure you want to leave?'
        e.returnValue = msg
        return msg
      }
      window.addEventListener('beforeunload', handler)
      return () => window.removeEventListener('beforeunload', handler)
    }
  }, [view])

  useEffect(() => () => {
    reconnectRunId.current = null
    if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
    if (ws.current) ws.current.close()
    clearInterval(timer.current)
  }, [])

  const fmtTime = (s) => {
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`
  }

  const errs = useMemo(() => logs.filter(l => l.lv === 'error').length, [logs])

  /* ─── IDLE ─── */
  if (view === 'idle') {
    return (
      <div className="h-screen relative bg-[#09090b] overflow-hidden">
        <div className="ambient" />
        <Suspense fallback={null}><GeometricScene dimmed={false} /></Suspense>
        <div className="absolute inset-0 z-10 flex items-center justify-center">
          <div className="w-full max-w-2xl px-6">
            {/* Header */}
            <div className="enter mb-12 text-center">
              <div className="inline-flex items-center gap-2 mb-6">
                <div className="w-2 h-2 rounded-full bg-blue-500" />
                <span className="text-[11px] font-semibold text-zinc-200 uppercase tracking-[0.2em]">Co-Scientist</span>
              </div>
              <h1 className="text-[42px] font-semibold leading-tight tracking-tight text-white mb-4">
                What would you like to<br />
                <span className="bg-gradient-to-r from-blue-400 to-violet-400 bg-clip-text text-transparent">investigate?</span>
              </h1>
              <p className="text-sm text-zinc-200 max-w-md mx-auto">
                Describe a research question. The system will search literature, generate hypotheses, run GPU experiments, and write a paper.
              </p>
              {/* Auth section */}
              <div className="mt-4">
                {user ? (
                  <div className="inline-flex items-center gap-2.5 px-3 py-1.5 rounded-full bg-zinc-800/60 border border-zinc-700/40">
                    {user.picture && <img src={user.picture} alt="" className="w-7 h-7 rounded-full" referrerPolicy="no-referrer" />}
                    <span className="text-[12px] text-zinc-300">{user.name}</span>
                    <button onClick={handleSignOut} className="text-[10px] text-zinc-300 hover:text-zinc-300 transition ml-1">Sign out</button>
                  </div>
                ) : (
                  <button onClick={handleGoogleLogin} className="inline-flex items-center gap-2 px-4 py-2 rounded-full bg-white text-zinc-800 text-[13px] font-medium hover:bg-zinc-100 transition shadow-sm">
                    <svg width="16" height="16" viewBox="0 0 24 24"><path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z" fill="#4285F4"/><path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/><path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" fill="#FBBC05"/><path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/></svg>
                    Sign in with Google
                  </button>
                )}
              </div>
            </div>

            {/* Input box with everything inside */}
            <div className="enter d2 mb-4">
              <div className="bg-zinc-900/90 border border-zinc-700/60 rounded-xl overflow-hidden focus-within:border-zinc-500 focus-within:ring-1 focus-within:ring-blue-500/20 transition-all backdrop-blur-md">
                <textarea
                  value={goal}
                  onChange={e => setGoal(e.target.value)}
                  placeholder="e.g. Investigate whether attention mechanisms improve robustness in ultra-lightweight CNNs..."
                  rows={3}
                  className="w-full bg-transparent text-[15px] text-white placeholder:text-zinc-300 px-5 pt-4 pb-2 resize-none focus:outline-none"
                  onKeyDown={e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) launch() }}
                />
                {/* Attached papers */}
                {attachedPapers.length > 0 && (
                  <div className="px-4 pb-2 flex flex-wrap gap-2">
                    {attachedPapers.map((f, i) => (
                      <div key={i} className="flex items-center gap-1.5 bg-blue-500/10 border border-blue-500/20 rounded-md px-2 py-1">
                        <FileText size={10} className="text-blue-400" />
                        <span className="text-[10px] text-blue-300 truncate max-w-[120px]">{f.name}</span>
                        <button onClick={() => setAttachedPapers(p => p.filter((_, j) => j !== i))} className="text-blue-400/50 hover:text-red-400 transition"><X size={10} /></button>
                      </div>
                    ))}
                  </div>
                )}

                {/* GPU picker inside input */}
                {showCompute && (
                  <div className="px-4 pb-3">
                    <div className="border-t border-zinc-800/50 pt-3 max-h-[360px] overflow-y-auto">

                      {/* Running Instances Section */}
                      {runningInstances.length > 0 && (
                        <div className="mb-3">
                          <div className="flex items-center gap-1.5 mb-2">
                            <Server size={11} className="text-emerald-500" />
                            <span className="text-[10px] text-zinc-200 uppercase tracking-wider font-medium">Running Instances</span>
                          </div>
                          <div className="space-y-1.5">
                            {runningInstances.map(inst => {
                              const isMultiGpu = (inst.instance_type || '').includes('8x') || (inst.instance_type || '').includes('_8x_')
                              const isInUse = isMultiGpu
                              const canSelect = !isInUse
                              return (
                                <button
                                  key={inst.id}
                                  onClick={() => {
                                    if (!canSelect) return
                                    setSelectedInstance(selectedInstance?.id === inst.id ? null : inst)
                                    if (selectedInstance?.id !== inst.id) setSelectedGpu(null)
                                  }}
                                  disabled={!canSelect}
                                  className={`w-full flex items-center gap-3 py-2.5 px-3 rounded-lg border text-left transition-all ${
                                    selectedInstance?.id === inst.id
                                      ? 'border-emerald-500/40 bg-emerald-500/10'
                                      : canSelect
                                        ? 'border-zinc-700/50 hover:border-zinc-600'
                                        : 'border-zinc-800/30 opacity-50 cursor-not-allowed'
                                  }`}
                                >
                                  <Server size={13} className={selectedInstance?.id === inst.id ? 'text-emerald-400' : 'text-zinc-300'} />
                                  <div className="flex-1 min-w-0">
                                    <div className="flex items-center gap-2">
                                      <span className={`text-[12px] font-medium ${selectedInstance?.id === inst.id ? 'text-white' : isInUse ? 'text-zinc-300' : 'text-zinc-300'}`}>
                                        {friendlyGpuName(inst.instance_type)}
                                      </span>
                                      {isInUse ? (
                                        <span className="flex items-center gap-1 text-[9px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 ml-auto">In use <Lock size={8} /></span>
                                      ) : (
                                        <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400">Active</span>
                                      )}
                                    </div>
                                    <div className="flex items-center gap-3 mt-0.5">
                                      <span className="text-[10px] text-zinc-300 font-mono">{inst.ip || 'N/A'}</span>
                                      {inst.region && <span className="text-[10px] text-zinc-400">{inst.region}</span>}
                                    </div>
                                  </div>
                                </button>
                              )
                            })}
                          </div>
                        </div>
                      )}

                      {/* Available to Launch Section */}
                      <div>
                        <div className="flex items-center justify-between mb-2">
                          <div className="flex items-center gap-1.5">
                            <Cpu size={11} className="text-blue-400" />
                            <span className="text-[10px] text-zinc-200 uppercase tracking-wider font-medium">Available to Launch</span>
                          </div>
                          {gpuAvailability === null && <span className="text-[10px] text-zinc-400">Checking...</span>}
                        </div>
                        <div className="space-y-1.5">
                          {GPU_TYPES.map(gpu => {
                            const avail = gpuAvailability ? gpuAvailability.find(g => g.id === gpu.id) : null
                            const isLocked = gpu.locked
                            const isAvailable = isLocked ? false : (avail ? avail.available : true)
                            const isSelected = !selectedInstance && selectedGpu === gpu.id
                            const canClick = isAvailable && !isLocked
                            return (
                              <button
                                key={gpu.id}
                                onClick={() => {
                                  if (!canClick) return
                                  setSelectedGpu(gpu.id)
                                  setSelectedInstance(null)
                                }}
                                className={`w-full flex items-center gap-3 py-2.5 px-3 rounded-lg border text-left transition-all ${
                                  isSelected
                                    ? 'border-blue-500/40 bg-blue-500/10'
                                    : canClick
                                      ? 'border-zinc-700/50 hover:border-zinc-600'
                                      : 'border-zinc-800/30 opacity-40 cursor-not-allowed'
                                }`}
                                disabled={!canClick}
                              >
                                <Cpu size={13} className={isSelected ? 'text-blue-400' : 'text-zinc-300'} />
                                <div className="flex-1 min-w-0">
                                  <div className="flex items-center gap-2">
                                    <span className={`text-[12px] font-medium ${isSelected ? 'text-white' : isLocked ? 'text-zinc-300' : 'text-zinc-300'}`}>{gpu.label}</span>
                                    <span className="text-[10px] text-zinc-400">{gpu.vram}</span>
                                    {isLocked ? (
                                      <span className="flex items-center gap-1 text-[9px] px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-300 ml-auto">
                                        In use <Lock size={8} />
                                      </span>
                                    ) : (
                                      <span className={`text-[9px] px-1.5 py-0.5 rounded ml-auto ${
                                        isAvailable ? 'bg-emerald-500/10 text-emerald-400' : 'bg-red-500/10 text-red-400'
                                      }`}>
                                        {avail ? (isAvailable ? 'Available' : 'Unavailable') : ''}
                                      </span>
                                    )}
                                  </div>
                                  <span className="text-[10px] text-zinc-300">{gpu.price}</span>
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      </div>

                    </div>
                  </div>
                )}

                {/* Bottom toolbar */}
                <div className="flex items-center justify-between px-4 pb-3">
                  <div className="flex items-center gap-2">
                    <label className="flex items-center gap-1.5 cursor-pointer text-zinc-200 hover:text-zinc-200 transition">
                      <FileText size={13} />
                      <span className="text-[11px]">PDF</span>
                      <input type="file" accept=".pdf" multiple className="hidden" onChange={e => setAttachedPapers(prev => [...prev, ...Array.from(e.target.files)])} />
                    </label>
                    <div className="w-px h-3 bg-zinc-700/50" />
                    <div className="flex items-center gap-1.5">
                      <span className="text-[10px] text-zinc-200">Novelty</span>
                      <input type="range" min={0} max={100} value={novelty} onChange={e => setNovelty(parseInt(e.target.value))} className="w-16 h-1 rounded-full appearance-none cursor-pointer" style={{ background: `linear-gradient(to right, #3b82f6 0%, #3b82f6 ${novelty}%, #27272a ${novelty}%, #27272a 100%)` }} />
                      <span className="text-[10px] text-blue-400 font-mono w-6">{novelty}%</span>
                    </div>
                    <div className="w-px h-3 bg-zinc-700/50" />
                    <button onClick={() => {
                      setShowCompute(!showCompute)
                      if (!gpuAvailability) {
                        fetch('/api/gpu-availability').then(r => r.json()).then(d => setGpuAvailability(d.gpus)).catch(() => {})
                      }
                      fetch('/api/running-instances').then(r => r.json()).then(d => setRunningInstances(d.instances || [])).catch(() => {})
                    }} className={`flex items-center gap-1.5 text-[11px] transition ${showCompute ? 'text-blue-400' : 'text-zinc-200 hover:text-zinc-200'}`}>
                      <Cpu size={13} />
                      <span>{selectedInstance ? 'Reuse' : (GPU_TYPES.find(g => g.id === selectedGpu)?.label || 'GPU')}</span>
                    </button>
                  </div>
                  <div className="flex items-center gap-3">
                    {(selectedGpu || selectedInstance) && (
                      <span className="text-[10px] text-zinc-300 flex items-center gap-1">
                        <Clock size={10} className="text-zinc-400" />
                        {selectedInstance ? '~1 hr (reuse)' : (GPU_TIME_ESTIMATES[selectedGpu] || '~2 hrs')}
                      </span>
                    )}
                    <button onClick={launch} disabled={!goal.trim()} className="flex items-center gap-2 px-5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors disabled:opacity-20 disabled:pointer-events-none">
                      Launch <ArrowRight size={14} />
                    </button>
                  </div>
                </div>
              </div>
              {/* Novelty message */}
              {novelty > 60 && (
                <div className={`mt-2 px-3 py-2 rounded-lg text-[11px] transition-all ${novelty > 85 ? 'bg-amber-500/10 border border-amber-500/20 text-amber-300' : 'bg-blue-500/10 border border-blue-500/20 text-blue-300'}`}>
                  {novelty > 85
                    ? '🔬 Maximum exploration — the system will strongly favor cross-disciplinary, unconventional ideas over safe incremental ones. Expect surprising directions.'
                    : novelty > 75
                      ? '💡 High exploration mode — the system will prioritize bold, less-explored research directions. Ideas with higher originality will be ranked above conventional approaches.'
                      : '✨ Elevated exploration — the system will give more weight to original, creative directions even if they carry higher uncertainty.'}
                </div>
              )}
            </div>

            {/* Examples */}
            <div className="enter d4 space-y-2">
              {EXAMPLES.map((ex, i) => (
                <button
                  key={i}
                  onClick={() => setGoal(ex)}
                  className="w-full text-left px-4 py-3 rounded-lg border border-transparent hover:border-zinc-600 hover:bg-zinc-800/50 transition-all group"
                >
                  <div className="flex items-center gap-3">
                    <ArrowRight size={12} className="text-zinc-200 group-hover:text-blue-400 transition-colors shrink-0" />
                    <span className="text-[13px] text-zinc-200 group-hover:text-white transition-colors">{ex}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    )
  }

  /* ─── RUNNING / COMPLETE ─── */
  const isComplete = view === 'complete'
  const phaseName = isComplete ? 'Complete' : phase ? phase.replace(/_/g, ' ') : 'Initializing'

  return (
    <div className="h-screen flex flex-col bg-[#09090b]">
      <Suspense fallback={null}><GeometricScene dimmed={true} /></Suspense>

      {/* Top bar */}
      <header className="border-b border-zinc-800/50 flex flex-col shrink-0 relative z-10">
        <div className="h-12 flex items-center px-4 gap-4">
        <div className="flex items-center gap-2.5">
          <div className={`w-2 h-2 rounded-full ${isComplete ? 'bg-emerald-500' : 'bg-blue-500 pulse'}`} />
          <span className="text-[11px] font-medium text-zinc-300 uppercase tracking-[0.15em]">Co-Scientist</span>
        </div>
        {!isComplete && (
          <div className={`w-2 h-2 rounded-full shrink-0 ${
            wsStatus === 'connected' ? 'bg-emerald-500' :
            wsStatus === 'connecting' ? 'bg-yellow-500 pulse' :
            'bg-red-500'
          }`} title={`WebSocket: ${wsStatus}`} />
        )}
        <div className="h-4 w-px bg-zinc-800" />
        <span className="text-[12px] text-zinc-200 capitalize">{phaseName}</span>
        <div className="w-40 h-1 bg-zinc-800 rounded-full overflow-hidden">
          <div className={`h-full rounded-full transition-all duration-700 ${isComplete ? 'bg-emerald-500' : 'bg-blue-500'}`} style={{ width: `${progress * 100}%` }} />
        </div>
        <span className="text-[11px] font-mono text-zinc-400">{Math.round(progress * 100)}%</span>

        <div className="flex-1" />

        <div className="flex items-center gap-4 text-[12px] font-mono">
          <span className="text-zinc-300 flex items-center gap-1.5"><Clock size={12} className="text-zinc-400" />{fmtTime(elapsed)}</span>
          <span className="text-zinc-300 flex items-center gap-1.5"><Zap size={12} className="text-zinc-400" />{calls}</span>
          <span className={`flex items-center gap-1.5 ${cost > 5 ? 'text-amber-400' : 'text-zinc-300'}`}><DollarSign size={12} />${cost.toFixed(2)}</span>
        </div>

        <div className="h-4 w-px bg-zinc-800" />

        {paper && (
          <a href={`/api/paper/${runId}`} target="_blank" rel="noopener noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-emerald-500/10 text-emerald-400 text-[11px] font-medium hover:bg-emerald-500/20 transition">
            <Download size={12} /> Paper
          </a>
        )}
        {!isComplete && (
          <button onClick={stop} className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-zinc-200 text-[11px] hover:bg-zinc-800 transition">
            <Square size={10} /> Stop
          </button>
        )}
        {isComplete && (
          <button onClick={() => { setView('idle'); setGoal(''); setRunId(null) }}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-zinc-200 text-[11px] hover:bg-zinc-800 transition">
            <Plus size={12} /> New
          </button>
        )}
        </div>
        {phase && PHASE_DESCRIPTIONS[phase] && (
          <div className="px-4 pb-2 -mt-1">
            <p className="text-[11px] text-blue-300/80 italic">{PHASE_DESCRIPTIONS[phase]}</p>
          </div>
        )}
      </header>

      <div className="flex-1 flex overflow-hidden relative z-10">
        {/* ─── LEFT: Pipeline ─── */}
        <aside className="w-56 border-r border-zinc-800/50 py-4 px-3 overflow-y-auto shrink-0">
          <p className="text-[10px] font-medium text-zinc-200 uppercase tracking-widest mb-3 px-2">Pipeline</p>
          {NODES.map((n, i) => {
            const st = isComplete ? 'done' : done.has(n.id) ? 'done' : n.id === phase ? 'active' : 'idle'
            const Icon = n.icon
            return (
              <div key={n.id} className="relative">
                {i < NODES.length - 1 && (
                  <div className={`absolute left-[19px] top-[36px] w-px h-4 transition-colors duration-500 ${st === 'done' || (NODES[i+1] && (done.has(NODES[i+1].id) || NODES[i+1].id === phase)) ? 'bg-emerald-500/30' : 'bg-zinc-800'}`} />
                )}
                <div className={`flex items-center gap-3 px-2 py-2 rounded-lg transition-all ${st === 'active' ? 'bg-blue-500/5' : ''}`}>
                  <div className={`w-[30px] h-[30px] rounded-md border flex items-center justify-center shrink-0 transition-all duration-500 ${
                    st === 'done' ? 'border-emerald-500/30 bg-emerald-500/5' :
                    st === 'active' ? 'border-blue-500/40 bg-blue-500/10' :
                    'border-zinc-800 bg-zinc-900/50'
                  }`}>
                    {st === 'done' ? <Check size={12} className="text-emerald-500" /> : <Icon size={12} className={st === 'active' ? 'text-blue-400' : 'text-zinc-200'} />}
                  </div>
                  <span className={`text-[12px] transition-colors duration-500 ${
                    st === 'done' ? 'text-emerald-500/70' :
                    st === 'active' ? 'text-blue-400' :
                    'text-zinc-200'
                  }`}>{n.label}</span>
                  {st === 'active' && <div className="w-1.5 h-1.5 rounded-full bg-blue-400 pulse ml-auto" />}
                </div>
              </div>
            )
          })}

          {/* Papers Found */}
          {foundPapers.length > 0 && (
            <div className="mt-4 border-t border-zinc-800/50 pt-3">
              <div className="flex items-center gap-2 px-2 mb-2">
                <BookOpen size={12} className="text-blue-400" />
                <span className="text-[10px] font-medium text-zinc-200 uppercase tracking-widest">Papers Found</span>
                <span className="ml-auto text-[10px] font-mono px-1.5 py-0.5 rounded bg-blue-500/10 text-blue-400">{foundPapers.length}</span>
              </div>
              <div className="max-h-[200px] overflow-y-auto space-y-1 px-1">
                {foundPapers.map(p => (
                  <div key={p.id} className={`px-2 py-1.5 rounded-md text-[11px] leading-snug ${p.placeholder ? 'text-zinc-400 italic' : 'text-zinc-200'} bg-zinc-900/40 border border-zinc-800/30 truncate`}>
                    {p.title}
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>

        {/* ─── CENTER ─── */}
        <main className="flex-1 flex flex-col min-w-0 overflow-hidden">
          {/* Research Ideas */}
          <section className="border-b border-zinc-800/50 overflow-auto" style={{ maxHeight: '42%', minHeight: 150 }}>
            <div className="px-5 py-3 flex items-center justify-between sticky top-0 bg-[#09090b]/90 backdrop-blur-sm z-10">
              <div className="flex items-center gap-2">
                <Lightbulb size={14} className="text-zinc-400" />
                <span className="text-[11px] font-medium text-zinc-300 uppercase tracking-wider">Research Ideas</span>
                {hyps.length > 0 && <span className="text-[11px] text-zinc-200 font-mono">{hyps.length}</span>}
              </div>
              {comparisons.length > 0 && (
                <div className="flex items-center gap-1.5">
                  <Swords size={12} className="text-zinc-400" />
                  <span className="text-[11px] text-zinc-200 font-mono">{comparisons.length} comparisons</span>
                </div>
              )}
            </div>
            <div className="px-5 pb-3">
              {hyps.length === 0 ? (
                <div className="py-6 space-y-3">
                  {[1, 2, 3].map(i => (
                    <div key={i} className="rounded-lg border border-zinc-800/40 bg-zinc-900/30 p-4 animate-pulse">
                      <div className="flex items-center gap-3">
                        <div className="w-6 h-6 rounded-md bg-zinc-800/80" />
                        <div className="flex-1 space-y-2">
                          <div className="h-3 bg-zinc-800/80 rounded w-3/4" />
                          <div className="h-2 bg-zinc-800/60 rounded w-1/2" />
                        </div>
                      </div>
                    </div>
                  ))}
                  <p className="text-[11px] text-zinc-300 text-center mt-2">Generating research ideas...</p>
                </div>
              ) : (
                <div className="space-y-2">
                  {[...hyps].sort((a, b) => (b.mu - 3 * b.sigma) - (a.mu - 3 * a.sigma)).map((h, i) => {
                    const score = parseFloat((h.mu - 3 * h.sigma).toFixed(1))
                    const isWin = i === 0 && isComplete
                    const isExpanded = expandedIdea === h.id
                    const qualityPct = Math.min(100, Math.max(0, h.mu * 2))
                    const confidencePct = Math.min(100, Math.max(0, (1 - h.sigma / 12) * 100))
                    let statusLabel = 'Pending'
                    let statusColor = 'bg-zinc-700 text-zinc-300'
                    if (isComplete) {
                      statusLabel = 'Ranked'
                      statusColor = 'bg-emerald-500/15 text-emerald-400'
                    } else if (comparisons.some(c => c.a === h.title || c.b === h.title)) {
                      statusLabel = 'Reviewing'
                      statusColor = 'bg-blue-500/15 text-blue-400'
                    }
                    return (
                      <div
                        key={h.id}
                        onClick={() => setExpandedIdea(isExpanded ? null : h.id)}
                        className={`rounded-lg border transition-all cursor-pointer ${
                          isWin ? 'border-emerald-500/30 bg-emerald-500/[0.04]' :
                          isExpanded ? 'border-zinc-700 bg-zinc-900/60' :
                          'border-zinc-800/40 bg-zinc-900/30 hover:border-zinc-700/60'
                        }`}
                      >
                        <div className="flex items-center gap-3 px-4 py-3">
                          <span className="text-[11px] font-mono text-zinc-300 w-5 shrink-0">{i + 1}</span>
                          <div className="flex-1 min-w-0">
                            <span className={`text-[13px] font-medium ${isWin ? 'text-emerald-400' : 'text-white'}`}>{h.title}</span>
                          </div>
                          <span className={`text-[9px] px-2 py-0.5 rounded-full font-medium ${statusColor}`}>{statusLabel}</span>
                          <span className={`text-[12px] font-mono font-semibold ${score > 0 ? 'text-emerald-400' : 'text-zinc-300'}`}>{score > 0 ? '+' : ''}{score}</span>
                          {isExpanded ? <ChevronUp size={12} className="text-zinc-400 shrink-0" /> : <ChevronDown size={12} className="text-zinc-400 shrink-0" />}
                        </div>
                        {isExpanded && (
                          <div className="px-4 pb-3 pt-1 border-t border-zinc-800/30 space-y-2.5">
                            <div>
                              <div className="flex items-center justify-between mb-1">
                                <span className="text-[10px] text-zinc-300 uppercase tracking-wider">Quality</span>
                                <span className="text-[10px] font-mono text-blue-400">{h.mu.toFixed(1)}</span>
                              </div>
                              <div className="w-full h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                                <div className="h-full bg-blue-500 rounded-full transition-all duration-500" style={{ width: `${qualityPct}%` }} />
                              </div>
                            </div>
                            <div>
                              <div className="flex items-center justify-between mb-1">
                                <span className="text-[10px] text-zinc-300 uppercase tracking-wider">Confidence</span>
                                <span className="text-[10px] font-mono text-zinc-200">{h.sigma.toFixed(1)} sigma</span>
                              </div>
                              <div className="w-full h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                                <div className="h-full bg-violet-500 rounded-full transition-all duration-500" style={{ width: `${confidencePct}%` }} />
                              </div>
                            </div>
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          </section>

          {/* Curated Activity Feed */}
          <section className="flex-1 flex flex-col overflow-hidden">
            <div className="px-5 py-3 flex items-center gap-2 shrink-0 border-b border-zinc-800/30">
              <span className="text-[11px] font-medium text-zinc-300 uppercase tracking-wider">Activity</span>
              <span className="text-[11px] text-zinc-200 font-mono">{logs.filter(l => classifyLog(l.msg)).length}</span>
              {(() => {
                const suppressed = logs.filter(l => !classifyLog(l.msg)).length
                if (suppressed > 0) return <span className="text-[10px] text-zinc-400 font-mono ml-1">({suppressed} internal)</span>
                return null
              })()}
              {errs > 0 && <span className="text-[10px] text-red-400/60 font-mono ml-1">{errs} errors</span>}
            </div>
            <div className="flex-1 overflow-auto px-5 py-3 space-y-2">
              {logs.map(l => {
                const classified = classifyLog(l.msg)
                if (!classified) return null
                const FEED_COLORS = {
                  phase: { bg: 'bg-blue-500/10', border: 'border-blue-500/20', text: 'text-blue-300', dot: 'bg-blue-400' },
                  papers: { bg: 'bg-blue-500/8', border: 'border-blue-500/15', text: 'text-blue-200', dot: 'bg-blue-400' },
                  ideas: { bg: 'bg-amber-500/10', border: 'border-amber-500/20', text: 'text-amber-200', dot: 'bg-amber-400' },
                  comparison: { bg: 'bg-violet-500/10', border: 'border-violet-500/20', text: 'text-violet-200', dot: 'bg-violet-400' },
                  experiment: { bg: 'bg-emerald-500/10', border: 'border-emerald-500/20', text: 'text-emerald-200', dot: 'bg-emerald-400' },
                  paper: { bg: 'bg-cyan-500/10', border: 'border-cyan-500/20', text: 'text-cyan-200', dot: 'bg-cyan-400' },
                  error: { bg: 'bg-red-500/10', border: 'border-red-500/20', text: 'text-red-300', dot: 'bg-red-400' },
                  success: { bg: 'bg-emerald-500/10', border: 'border-emerald-500/20', text: 'text-emerald-300', dot: 'bg-emerald-400' },
                  gap: { bg: 'bg-purple-500/10', border: 'border-purple-500/20', text: 'text-purple-200', dot: 'bg-purple-400' },
                  rank: { bg: 'bg-amber-500/8', border: 'border-amber-500/15', text: 'text-amber-200', dot: 'bg-amber-400' },
                  system: { bg: 'bg-violet-500/8', border: 'border-violet-500/15', text: 'text-violet-200', dot: 'bg-violet-400' },
                  info: { bg: 'bg-zinc-800/40', border: 'border-zinc-700/30', text: 'text-zinc-200', dot: 'bg-zinc-500' },
                }
                const colors = FEED_COLORS[classified.type] || FEED_COLORS.info
                if (classified.type === 'phase') {
                  return (
                    <div key={l.id} className={`slide-log rounded-lg ${colors.bg} border ${colors.border} px-4 py-3`}>
                      <div className="flex items-center gap-2.5">
                        <div className={`w-2 h-2 rounded-full ${colors.dot} pulse`} />
                        <span className={`text-[13px] font-semibold ${colors.text} uppercase tracking-wide`}>{classified.label}...</span>
                      </div>
                      {PHASE_DESCRIPTIONS[phase] && (
                        <p className="text-[11px] text-zinc-300 mt-1.5 ml-[18px]">{PHASE_DESCRIPTIONS[phase]}</p>
                      )}
                    </div>
                  )
                }
                return (
                  <div key={l.id} className={`slide-log flex items-start gap-2.5 rounded-md ${colors.bg} border ${colors.border} px-3 py-2`}>
                    <div className={`w-1.5 h-1.5 rounded-full mt-[5px] shrink-0 ${colors.dot}`} />
                    <div className="flex-1 min-w-0">
                      <span className={`text-[12px] ${colors.text} break-words`}>{classified.label}</span>
                      <span className="text-[10px] text-zinc-400 ml-2">{l.ts.toTimeString().slice(0, 8)}</span>
                    </div>
                  </div>
                )
              })}
              <div ref={logEnd} />
            </div>
          </section>
        </main>

        {/* ─── RIGHT: Telemetry + Intervene ─── */}
        <aside className="w-60 border-l border-zinc-800/50 py-4 px-4 overflow-y-auto shrink-0 flex flex-col">
          <p className="text-[10px] font-medium text-zinc-200 uppercase tracking-widest mb-3">Telemetry</p>
          <div className="grid grid-cols-2 gap-2 mb-6">
            <Stat label="Papers" value={foundPapers.length} color="text-blue-400" />
            <Stat label="Research Ideas" value={hyps.length} color="text-amber-400" />
            <Stat label="Comparisons" value={comparisons.length} color="text-violet-400" />
            <Stat label="Experiments" value={logs.filter(l => l.msg?.includes('Phase') && l.msg?.includes('PASSED')).length} color="text-emerald-400" />
          </div>

          {!isComplete && (
            <>
              <p className="text-[10px] font-medium text-zinc-200 uppercase tracking-widest mb-3">Intervene</p>
              <div className="space-y-2 flex-1">
                <IntBtn icon={MessageSquare} label="Send Feedback" active={intervene === 'fb'} onClick={() => setIntervene(intervene === 'fb' ? null : 'fb')} />
                {intervene === 'fb' && <MiniForm placeholder="Feedback..." color="blue" onSubmit={(v) => {
                  fetch(`/api/run/${runId}/feedback`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders }, body: JSON.stringify({ feedback: v }) })
                    .then(() => { addLog('success', 'Feedback sent.'); setIntervene(null) })
                    .catch(e => addLog('error', e.message))
                }} onCancel={() => setIntervene(null)} />}

                <IntBtn icon={Lightbulb} label="Add Research Idea" active={intervene === 'hyp'} onClick={() => setIntervene(intervene === 'hyp' ? null : 'hyp')} />
                {intervene === 'hyp' && <MiniHypForm onSubmit={(t, d) => {
                  fetch(`/api/run/${runId}/hypothesis`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders }, body: JSON.stringify({ title: t, description: d, rationale: d, proposal: t }) })
                    .then(() => { addLog('success', `Research Idea: ${t}`); setIntervene(null); setHyps(p => [...p, { id: `inj${Date.now()}`, title: t, mu: 25, sigma: 8.333, status: 'injected' }]) })
                    .catch(e => addLog('error', e.message))
                }} onCancel={() => setIntervene(null)} />}

                <IntBtn icon={Target} label="Refine Goal" active={intervene === 'goal'} onClick={() => setIntervene(intervene === 'goal' ? null : 'goal')} />
                {intervene === 'goal' && <MiniForm placeholder="New goal..." initial={goal} color="amber" onSubmit={(v) => {
                  fetch(`/api/run/${runId}/refine-goal`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...authHeaders }, body: JSON.stringify({ goal: v }) })
                    .then(() => { addLog('success', 'Goal refined.'); setGoal(v); setIntervene(null) })
                    .catch(e => addLog('error', e.message))
                }} onCancel={() => setIntervene(null)} />}
              </div>
            </>
          )}
        </aside>
      </div>

      {/* Floating stop button */}
      {!isComplete && (
        <button
          onClick={stop}
          className="fixed bottom-6 right-6 z-50 flex items-center gap-2 px-5 py-3 rounded-xl bg-red-600/90 hover:bg-red-500 text-white text-sm font-medium shadow-lg shadow-red-900/30 backdrop-blur-sm transition-all hover:scale-105"
        >
          <Square size={14} />
          Stop Pipeline
        </button>
      )}
    </div>
  )
}

/* ─── Small Components ─── */

function Stat({ label, value, color }) {
  return (
    <div className="bg-zinc-900/50 border border-zinc-800/50 rounded-lg p-3">
      <div className={`text-lg font-semibold font-mono ${color}`}>{value}</div>
      <div className="text-[9px] text-zinc-400 uppercase tracking-wider mt-0.5">{label}</div>
    </div>
  )
}

function IntBtn({ icon: Icon, label, active, onClick }) {
  return (
    <button onClick={onClick}
      className={`w-full flex items-center gap-2.5 px-3 py-2.5 rounded-lg text-[12px] text-left transition-all ${
        active ? 'bg-zinc-800 text-zinc-300' : 'text-zinc-300 hover:bg-zinc-900 hover:text-zinc-200'
      }`}>
      <Icon size={14} className="shrink-0" />
      {label}
    </button>
  )
}

function MiniForm({ placeholder, color = 'blue', initial = '', onSubmit, onCancel }) {
  const [v, setV] = useState(initial)
  const colors = { blue: 'bg-blue-600 hover:bg-blue-500', amber: 'bg-amber-600 hover:bg-amber-500' }
  return (
    <div className="fade space-y-2">
      <textarea value={v} onChange={e => setV(e.target.value)} placeholder={placeholder} rows={3} autoFocus
        className="w-full bg-zinc-900 border border-zinc-800 rounded-lg text-[12px] text-zinc-300 placeholder:text-zinc-300 px-3 py-2 resize-none focus:outline-none focus:border-zinc-700" />
      <div className="flex gap-2">
        <button onClick={() => onSubmit(v)} disabled={!v.trim()} className={`px-3 py-1.5 rounded-md text-white text-[11px] font-medium transition ${colors[color]} disabled:opacity-30`}>
          <Send size={10} className="inline mr-1" />Send
        </button>
        <button onClick={onCancel} className="px-2 py-1.5 text-zinc-400 hover:text-zinc-200 transition"><X size={14} /></button>
      </div>
    </div>
  )
}


function MiniHypForm({ onSubmit, onCancel }) {
  const [t, setT] = useState('')
  const [d, setD] = useState('')
  return (
    <div className="fade space-y-2">
      <input value={t} onChange={e => setT(e.target.value)} placeholder="Title" autoFocus
        className="w-full bg-zinc-900 border border-zinc-800 rounded-lg text-[12px] text-zinc-300 placeholder:text-zinc-300 px-3 py-2 focus:outline-none focus:border-zinc-700" />
      <textarea value={d} onChange={e => setD(e.target.value)} placeholder="Description" rows={2}
        className="w-full bg-zinc-900 border border-zinc-800 rounded-lg text-[12px] text-zinc-300 placeholder:text-zinc-300 px-3 py-2 resize-none focus:outline-none focus:border-zinc-700" />
      <div className="flex gap-2">
        <button onClick={() => onSubmit(t, d)} disabled={!t.trim()} className="px-3 py-1.5 rounded-md bg-violet-600 hover:bg-violet-500 text-white text-[11px] font-medium transition disabled:opacity-30">
          <Send size={10} className="inline mr-1" />Inject
        </button>
        <button onClick={onCancel} className="px-2 py-1.5 text-zinc-400 hover:text-zinc-200 transition"><X size={14} /></button>
      </div>
    </div>
  )
}
