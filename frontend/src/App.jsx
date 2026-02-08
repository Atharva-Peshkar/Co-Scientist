import React, { useState, useEffect, useRef, useCallback, lazy, Suspense } from 'react'
import CommandBar from './components/CommandBar.jsx'
import ResearchBrief from './components/ResearchBrief.jsx'
import PipelineView from './components/PipelineView.jsx'
import HypothesisArena from './components/HypothesisArena.jsx'
import ActivityFeed from './components/ActivityFeed.jsx'
import RunsSidebar from './components/RunsSidebar.jsx'
import CostTracker from './components/CostTracker.jsx'

const NeuralBackground = lazy(() => import('./components/NeuralBackground.jsx'))

const LOG_BUFFER_SIZE = 2000
const RECONNECT_DELAY_MS = 3000
const COST_PER_LLM_CALL = 0.003

const PHASE_MAP = {
  ingest: 'literature_ingestion',
  mine_gaps: 'gap_mining',
  supervisor_loop: 'hypothesis_generation',
  generate: 'hypothesis_generation',
  reflect: 'reflection',
  rank: 'tournament',
  evolve: 'evolution',
  meta_review: 'meta_review',
  experiment_design: 'experiment_design',
  adaptive_execute: 'experiment_execution',
  statistical_analysis: 'statistical_analysis',
  verdict_tribunal: 'verdict_analysis',
  visualization: 'visualization',
  multi_pass_paper: 'paper_writing',
  reproducibility_package: 'reproducibility',
  compile_pdf_remote: 'compiling',
}

function createLogEntry(level, message, details = null) {
  return {
    id: Date.now() + Math.random(),
    ts: new Date(),
    level,
    message,
    details,
  }
}

function createHypothesis(index) {
  return {
    id: `h-${Date.now()}-${index}`,
    title: `Hypothesis ${index + 1}`,
    mu: 25.0,
    sigma: 8.333,
    elo: 1200,
    status: 'pending',
  }
}

export default function App() {
  // -- View state machine: idle | running | complete --
  const [view, setView] = useState('idle')
  const [activeTab, setActiveTab] = useState('overview')
  const [sidebarOpen, setSidebarOpen] = useState(false)

  // -- Run metadata --
  const [runId, setRunId] = useState(null)
  const [goal, setGoal] = useState('')

  // -- Pipeline telemetry --
  const [logs, setLogs] = useState([])
  const [currentPhase, setCurrentPhase] = useState(null)
  const [progress, setProgress] = useState(0)
  const [hypotheses, setHypotheses] = useState([])
  const [matches, setMatches] = useState([])

  // -- Cost tracking --
  const [elapsedSec, setElapsedSec] = useState(0)
  const [tokenCost, setTokenCost] = useState(0)
  const [llmCalls, setLlmCalls] = useState(0)
  const [paperReady, setPaperReady] = useState(false)

  // -- Refs --
  const wsRef = useRef(null)
  const timerRef = useRef(null)
  const startTimeRef = useRef(null)
  const reconnectTimerRef = useRef(null)
  const shouldReconnectRef = useRef(false)

  // -- Intervention form state --
  const [interventionForm, setInterventionForm] = useState(null)
  const [interventionLoading, setInterventionLoading] = useState(false)

  // ────────────────────────────────────────────
  //  Log management
  // ────────────────────────────────────────────

  const addLog = useCallback(function addLog(level, message, details) {
    setLogs(function (prev) {
      const entry = createLogEntry(level, message, details)
      const next = [...prev, entry]
      if (next.length > LOG_BUFFER_SIZE) {
        return next.slice(next.length - LOG_BUFFER_SIZE)
      }
      return next
    })
  }, [])

  // ────────────────────────────────────────────
  //  Hypothesis and match parsing from log text
  // ────────────────────────────────────────────

  const parseHypotheses = useCallback(function parseHypotheses(msg) {
    // "Generated N hypotheses"
    const generatedMatch = msg.match(/Generated (\d+) hypotheses/)
    if (generatedMatch) {
      const count = parseInt(generatedMatch[1], 10)
      setHypotheses(function (prev) {
        const newHyps = []
        for (let i = 0; i < count; i++) {
          newHyps.push(createHypothesis(prev.length + i))
        }
        return [...prev, ...newHyps]
      })
    }

    // "Parsed N hypotheses from LLM"
    const parsedMatch = msg.match(/Parsed (\d+) hypotheses/)
    if (parsedMatch) {
      const count = parseInt(parsedMatch[1], 10)
      setHypotheses(function (prev) {
        if (prev.length >= count) return prev
        const newHyps = []
        for (let i = 0; i < count - prev.length; i++) {
          newHyps.push(createHypothesis(prev.length + i))
        }
        return [...prev, ...newHyps]
      })
    }

    // "Match: X vs Y -> winner" with TrueSkill scores
    const matchPattern = /Match: (.{1,40}) vs (.{1,40}) .+ A: .+=(.+?) .+=(.+?) \| B: .+=(.+?) .+=(.+)/
    const tournamentMatch = msg.match(matchPattern)
    if (tournamentMatch) {
      setMatches(function (prev) {
        return [...prev, { a: tournamentMatch[1].trim(), b: tournamentMatch[2].trim() }]
      })

      const muAMatch = msg.match(/A: .*?(\d+\.\d)/)
      const muBMatch = msg.match(/B: .*?(\d+\.\d)/)
      const muA = parseFloat(muAMatch ? muAMatch[1] : '25')
      const muB = parseFloat(muBMatch ? muBMatch[1] : '25')

      setHypotheses(function (prev) {
        return prev.map(function (h) {
          if (h.title.includes(tournamentMatch[1].trim().slice(0, 15))) {
            return { ...h, mu: muA }
          }
          if (h.title.includes(tournamentMatch[2].trim().slice(0, 15))) {
            return { ...h, mu: muB }
          }
          return h
        })
      })
    }
  }, [])

  // ────────────────────────────────────────────
  //  WebSocket message handler
  // ────────────────────────────────────────────

  const handleLogMessage = useCallback(function handleLogMessage(data) {
    if (data.type === 'phase') {
      const mappedPhase = PHASE_MAP[data.phase] || data.phase
      setCurrentPhase(mappedPhase)
      setProgress(data.progress || 0)
      addLog('phase', `Phase: ${mappedPhase}`)
      return
    }

    if (data.type === 'log') {
      const phase = data.phase ? (PHASE_MAP[data.phase] || data.phase) : null
      if (phase) {
        setCurrentPhase(phase)
      }
      if (typeof data.progress === 'number') {
        setProgress(data.progress)
      }

      const level = data.level || 'info'
      addLog(level, data.message)
      parseHypotheses(data.message || '')

      if (data.message && data.message.includes('HTTP Request: POST')) {
        setLlmCalls(function (prev) { return prev + 1 })
        setTokenCost(function (prev) { return prev + COST_PER_LLM_CALL })
      }
      return
    }

    if (data.type === 'complete') {
      setView('complete')
      setCurrentPhase('complete')
      setProgress(1)
      setPaperReady(true)
      shouldReconnectRef.current = false
      clearInterval(timerRef.current)
      addLog('success', 'Research pipeline completed!')
      return
    }

    if (data.type === 'error') {
      addLog('error', data.message)
    }
  }, [addLog, parseHypotheses])

  // ────────────────────────────────────────────
  //  WebSocket connection with auto-reconnect
  // ────────────────────────────────────────────

  const disconnectWebSocket = useCallback(function disconnectWebSocket() {
    shouldReconnectRef.current = false
    clearTimeout(reconnectTimerRef.current)
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
  }, [])

  const connectWebSocket = useCallback(function connectWebSocket(targetRunId) {
    disconnectWebSocket()
    shouldReconnectRef.current = true

    function attemptConnect() {
      if (!shouldReconnectRef.current) return

      const ws = new WebSocket(`ws://localhost:8000/ws/logs/${targetRunId}`)

      ws.onopen = function () {
        addLog('system', 'Connected to pipeline')
      }

      ws.onmessage = function (event) {
        const parsed = JSON.parse(event.data)
        handleLogMessage(parsed)
      }

      ws.onerror = function () {
        addLog('error', 'WebSocket connection error')
      }

      ws.onclose = function () {
        wsRef.current = null
        if (shouldReconnectRef.current) {
          addLog('warning', `Connection lost. Reconnecting in ${RECONNECT_DELAY_MS / 1000}s...`)
          reconnectTimerRef.current = setTimeout(attemptConnect, RECONNECT_DELAY_MS)
        }
      }

      wsRef.current = ws
    }

    attemptConnect()
  }, [disconnectWebSocket, addLog, handleLogMessage])

  // ────────────────────────────────────────────
  //  Timer management
  // ────────────────────────────────────────────

  function startTimer() {
    clearInterval(timerRef.current)
    startTimeRef.current = Date.now()
    setElapsedSec(0)
    timerRef.current = setInterval(function () {
      setElapsedSec(Math.floor((Date.now() - startTimeRef.current) / 1000))
    }, 1000)
  }

  function stopTimer() {
    clearInterval(timerRef.current)
  }

  // ────────────────────────────────────────────
  //  State reset
  // ────────────────────────────────────────────

  function resetRunState() {
    setLogs([])
    setHypotheses([])
    setMatches([])
    setLlmCalls(0)
    setTokenCost(0)
    setPaperReady(false)
    setCurrentPhase(null)
    setProgress(0)
    setActiveTab('overview')
    setInterventionForm(null)
  }

  // ────────────────────────────────────────────
  //  Handlers
  // ────────────────────────────────────────────

  async function handleStart(researchGoal, constraints) {
    setGoal(researchGoal)
    resetRunState()
    setView('running')
    setCurrentPhase('initializing')
    startTimer()
    addLog('system', 'Launching Co-Scientist pipeline...')

    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: researchGoal, constraints }),
      })
      const data = await res.json()

      if (!data.run_id) {
        throw new Error(data.error || 'Failed to start run')
      }

      setRunId(data.run_id)
      connectWebSocket(data.run_id)
      addLog('info', `Run ${data.run_id} started`)
    } catch (err) {
      setView('idle')
      stopTimer()
      addLog('error', `Launch failed: ${err.message}`)
    }
  }

  async function handleStop() {
    if (runId) {
      try {
        await fetch(`/api/run/${runId}`, { method: 'DELETE' })
      } catch {
        // Swallow network errors on stop
      }
    }
    disconnectWebSocket()
    stopTimer()
    setView('idle')
    setCurrentPhase(null)
    addLog('warning', 'Pipeline stopped by user')
  }

  async function handleSelectRun(selectedRunId) {
    disconnectWebSocket()
    resetRunState()
    setRunId(selectedRunId)
    setView('running')
    setCurrentPhase('initializing')
    startTimer()

    try {
      const res = await fetch(`/api/run/${selectedRunId}/logs`)
      const data = await res.json()

      if (data.logs) {
        for (const entry of data.logs) {
          const msg = typeof entry === 'string' ? entry : (entry.message || '')
          addLog('info', msg)
          parseHypotheses(msg)
        }
      }
    } catch {
      addLog('warning', 'No saved logs found')
    }

    stopTimer()
    setView('complete')
    setCurrentPhase('complete')
    setProgress(1)
    setPaperReady(true)
  }

  function handleNewResearch() {
    disconnectWebSocket()
    stopTimer()
    resetRunState()
    setView('idle')
    setRunId(null)
    setGoal('')
  }

  // ────────────────────────────────────────────
  //  Intervention handlers
  // ────────────────────────────────────────────

  async function handleSubmitFeedback(feedback) {
    if (!runId || !feedback.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feedback }),
      })
      addLog('success', `Feedback injected: "${feedback.slice(0, 80)}..."`)
      setInterventionForm(null)
    } catch (err) {
      addLog('error', `Feedback failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  async function handleSubmitHypothesis(title, description, rationale, proposal) {
    if (!runId || !title.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/hypothesis`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, description, rationale, proposal }),
      })
      addLog('success', `Hypothesis injected: "${title}"`)
      setInterventionForm(null)
      setHypotheses(function (prev) {
        return [...prev, {
          id: `h-injected-${Date.now()}`,
          title,
          mu: 25.0,
          sigma: 8.333,
          elo: 1200,
          status: 'injected',
        }]
      })
    } catch (err) {
      addLog('error', `Hypothesis injection failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  async function handleRefineGoal(newGoal) {
    if (!runId || !newGoal.trim()) return
    setInterventionLoading(true)
    try {
      await fetch(`/api/run/${runId}/refine-goal`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: newGoal }),
      })
      setGoal(newGoal)
      addLog('success', `Goal refined: "${newGoal.slice(0, 80)}..."`)
      setInterventionForm(null)
    } catch (err) {
      addLog('error', `Goal refinement failed: ${err.message}`)
    }
    setInterventionLoading(false)
  }

  // ────────────────────────────────────────────
  //  Cleanup on unmount
  // ────────────────────────────────────────────

  useEffect(function () {
    return function () {
      disconnectWebSocket()
      stopTimer()
    }
  }, [disconnectWebSocket])

  // ────────────────────────────────────────────
  //  Derived state
  // ────────────────────────────────────────────

  const isRunning = view === 'running'
  const isComplete = view === 'complete'
  const isActive = isRunning || isComplete

  const stats = {
    papers: logs.filter(function (l) { return l.message && l.message.includes('paper') }).length,
    hypotheses: hypotheses.length,
    matches: matches.length,
    reviews: logs.filter(function (l) { return l.level === 'phase' && l.message.includes('reflection') }).length,
  }

  // ────────────────────────────────────────────
  //  Tab content renderer
  // ────────────────────────────────────────────

  function renderTabContent() {
    if (activeTab === 'overview') {
      return (
        <div className="flex-1 flex flex-col overflow-hidden">
          <PipelineView currentPhase={currentPhase} progress={progress} />
          <div className="flex-1 overflow-auto px-6 pb-4">
            <HypothesisArena
              hypotheses={hypotheses}
              matches={matches}
              isComplete={isComplete}
              paperReady={paperReady}
              runId={runId}
              goal={goal}
            />
          </div>
        </div>
      )
    }

    if (activeTab === 'hypotheses') {
      return (
        <div className="flex-1 overflow-auto px-6 py-4">
          <HypothesisArena
            hypotheses={hypotheses}
            matches={matches}
            isComplete={isComplete}
            paperReady={paperReady}
            runId={runId}
            goal={goal}
          />
        </div>
      )
    }

    if (activeTab === 'logs') {
      return (
        <div className="flex-1 flex flex-col overflow-hidden">
          <ActivityFeed logs={logs} currentPhase={currentPhase} isRunning={isRunning} />
        </div>
      )
    }

    if (activeTab === 'intervene') {
      return (
        <InterventionPanel
          isRunning={isRunning}
          interventionForm={interventionForm}
          interventionLoading={interventionLoading}
          onOpenForm={setInterventionForm}
          onSubmitFeedback={handleSubmitFeedback}
          onSubmitHypothesis={handleSubmitHypothesis}
          onRefineGoal={handleRefineGoal}
          goal={goal}
        />
      )
    }

    return null
  }

  // ────────────────────────────────────────────
  //  Render
  // ────────────────────────────────────────────

  return (
    <div className="h-screen flex flex-col bg-[#060609] overflow-hidden">
      {/* Three.js neural network background */}
      <Suspense fallback={null}>
        <NeuralBackground intensity={isActive ? 'dimmed' : 'full'} />
      </Suspense>
      <div className="noise-overlay" />

      <CommandBar
        isRunning={isRunning}
        isComplete={isComplete}
        currentPhase={currentPhase}
        progress={progress}
        onStop={handleStop}
        onToggleSidebar={function () { setSidebarOpen(function (prev) { return !prev }) }}
        paperReady={paperReady}
        runId={runId}
        activeTab={activeTab}
        onTabChange={setActiveTab}
      />

      <div className="flex-1 flex overflow-hidden">
        <RunsSidebar
          open={sidebarOpen}
          onClose={function () { setSidebarOpen(false) }}
          onSelectRun={handleSelectRun}
          activeRunId={runId}
          onNewResearch={handleNewResearch}
        />

        {view === 'idle' && (
          <ResearchBrief onStart={handleStart} />
        )}

        {isActive && (
          <>
            {/* Main tabbed content */}
            <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
              {renderTabContent()}
            </div>

            {/* Right panel: live stats + intervention shortcuts */}
            <RightPanel
              stats={stats}
              isRunning={isRunning}
              isComplete={isComplete}
              currentPhase={currentPhase}
              interventionForm={interventionForm}
              interventionLoading={interventionLoading}
              onOpenForm={setInterventionForm}
              onSubmitFeedback={handleSubmitFeedback}
              onSubmitHypothesis={handleSubmitHypothesis}
              onRefineGoal={handleRefineGoal}
              goal={goal}
            />
          </>
        )}
      </div>

      {isActive && (
        <CostTracker
          elapsedSec={elapsedSec}
          llmCalls={llmCalls}
          tokenCost={tokenCost}
          progress={progress}
          isRunning={isRunning}
          hypothesisCount={hypotheses.length}
          matchCount={matches.length}
        />
      )}
    </div>
  )
}

// ════════════════════════════════════════════════
//  Right Panel (live stats + intervention buttons)
// ════════════════════════════════════════════════

function RightPanel({
  stats,
  isRunning,
  isComplete,
  currentPhase,
  interventionForm,
  interventionLoading,
  onOpenForm,
  onSubmitFeedback,
  onSubmitHypothesis,
  onRefineGoal,
  goal,
}) {
  return (
    <div className="w-72 xl:w-80 border-l border-white/[0.04] flex flex-col bg-black/20 shrink-0">
      {/* Live stats */}
      <div className="px-4 py-4 border-b border-white/[0.04]">
        <div className="flex items-center gap-2 mb-3">
          {isRunning && <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 status-live" />}
          {isComplete && <div className="w-1.5 h-1.5 rounded-full bg-emerald-400" />}
          <span className="text-[10px] font-semibold text-white/40 uppercase tracking-widest">
            Live Telemetry
          </span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <StatCard label="Papers Found" value={stats.papers} color="cyan" />
          <StatCard label="Hypotheses" value={stats.hypotheses} color="amber" />
          <StatCard label="Matches" value={stats.matches} color="purple" />
          <StatCard label="Reviews" value={stats.reviews} color="green" />
        </div>
      </div>

      {/* Phase indicator */}
      {currentPhase && currentPhase !== 'complete' && (
        <div className="px-4 py-3 border-b border-white/[0.04]">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-cyan-400 status-live" />
            <span className="text-[11px] text-cyan-400/80 font-medium">{currentPhase}</span>
          </div>
        </div>
      )}

      {/* Intervention buttons */}
      {isRunning && (
        <div className="px-4 py-4 flex-1 overflow-auto">
          <span className="text-[10px] font-semibold text-white/30 uppercase tracking-widest mb-3 block">
            Intervene
          </span>
          <div className="space-y-2">
            <button
              className="intervention-btn"
              onClick={function () { onOpenForm(interventionForm === 'feedback' ? null : 'feedback') }}
            >
              <span className="w-5 h-5 rounded-md bg-cyan-500/10 flex items-center justify-center shrink-0">
                <span className="text-[10px] text-cyan-400">FB</span>
              </span>
              <span className="flex-1">Inject Feedback</span>
            </button>

            <button
              className="intervention-btn"
              onClick={function () { onOpenForm(interventionForm === 'hypothesis' ? null : 'hypothesis') }}
            >
              <span className="w-5 h-5 rounded-md bg-purple-500/10 flex items-center justify-center shrink-0">
                <span className="text-[10px] text-purple-400">H+</span>
              </span>
              <span className="flex-1">Inject Hypothesis</span>
            </button>

            <button
              className="intervention-btn"
              onClick={function () { onOpenForm(interventionForm === 'refine' ? null : 'refine') }}
            >
              <span className="w-5 h-5 rounded-md bg-amber-500/10 flex items-center justify-center shrink-0">
                <span className="text-[10px] text-amber-400">RG</span>
              </span>
              <span className="flex-1">Refine Goal</span>
            </button>
          </div>

          {/* Inline intervention forms */}
          {interventionForm === 'feedback' && (
            <FeedbackForm
              loading={interventionLoading}
              onSubmit={onSubmitFeedback}
              onCancel={function () { onOpenForm(null) }}
            />
          )}
          {interventionForm === 'hypothesis' && (
            <HypothesisForm
              loading={interventionLoading}
              onSubmit={onSubmitHypothesis}
              onCancel={function () { onOpenForm(null) }}
            />
          )}
          {interventionForm === 'refine' && (
            <RefineGoalForm
              loading={interventionLoading}
              currentGoal={goal}
              onSubmit={onRefineGoal}
              onCancel={function () { onOpenForm(null) }}
            />
          )}
        </div>
      )}
    </div>
  )
}

// ════════════════════════════════════════════════
//  Stat Card
// ════════════════════════════════════════════════

function StatCard({ label, value, color }) {
  const colorMap = {
    cyan: 'text-cyan-400 bg-cyan-400/5 border-cyan-400/10',
    amber: 'text-amber-400 bg-amber-400/5 border-amber-400/10',
    purple: 'text-purple-400 bg-purple-400/5 border-purple-400/10',
    green: 'text-emerald-400 bg-emerald-400/5 border-emerald-400/10',
  }

  return (
    <div className={`rounded-lg border p-2.5 ${colorMap[color]}`}>
      <div className={`text-lg font-bold font-mono ${colorMap[color].split(' ')[0]}`}>
        {value}
      </div>
      <div className="text-[9px] text-white/30 uppercase tracking-wider mt-0.5">{label}</div>
    </div>
  )
}

// ════════════════════════════════════════════════
//  Intervention Panel (full tab view)
// ════════════════════════════════════════════════

function InterventionPanel({
  isRunning,
  interventionForm,
  interventionLoading,
  onOpenForm,
  onSubmitFeedback,
  onSubmitHypothesis,
  onRefineGoal,
  goal,
}) {
  if (!isRunning) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <div className="text-center">
          <div className="w-14 h-14 rounded-2xl bg-white/[0.02] border border-white/[0.06] flex items-center justify-center mx-auto mb-4">
            <span className="text-xl">&#128274;</span>
          </div>
          <p className="text-sm text-white/30 font-medium mb-1">Interventions Locked</p>
          <p className="text-xs text-white/15">Available only while a pipeline is running</p>
        </div>
      </div>
    )
  }

  return (
    <div className="flex-1 overflow-auto px-6 py-6">
      <h2 className="text-sm font-semibold text-white/70 mb-1">Human-in-the-Loop</h2>
      <p className="text-xs text-white/30 mb-6">
        Steer the research pipeline in real time. Your interventions are injected into the next agent cycle.
      </p>

      <div className="space-y-4">
        {/* Feedback card */}
        <div className="card p-4">
          <div className="flex items-center gap-2 mb-2">
            <div className="w-7 h-7 rounded-lg bg-cyan-500/10 flex items-center justify-center">
              <span className="text-xs text-cyan-400 font-bold">FB</span>
            </div>
            <div>
              <h3 className="text-xs font-semibold text-white/70">Inject Feedback</h3>
              <p className="text-[10px] text-white/25">Guide hypothesis generation or experiment design</p>
            </div>
          </div>
          {interventionForm === 'feedback' ? (
            <FeedbackForm
              loading={interventionLoading}
              onSubmit={onSubmitFeedback}
              onCancel={function () { onOpenForm(null) }}
            />
          ) : (
            <button
              onClick={function () { onOpenForm('feedback') }}
              className="w-full text-left text-[11px] text-cyan-400/60 hover:text-cyan-400/80 transition mt-2"
            >
              + Write feedback...
            </button>
          )}
        </div>

        {/* Hypothesis card */}
        <div className="card p-4">
          <div className="flex items-center gap-2 mb-2">
            <div className="w-7 h-7 rounded-lg bg-purple-500/10 flex items-center justify-center">
              <span className="text-xs text-purple-400 font-bold">H+</span>
            </div>
            <div>
              <h3 className="text-xs font-semibold text-white/70">Inject Hypothesis</h3>
              <p className="text-[10px] text-white/25">Add your own hypothesis to the tournament</p>
            </div>
          </div>
          {interventionForm === 'hypothesis' ? (
            <HypothesisForm
              loading={interventionLoading}
              onSubmit={onSubmitHypothesis}
              onCancel={function () { onOpenForm(null) }}
            />
          ) : (
            <button
              onClick={function () { onOpenForm('hypothesis') }}
              className="w-full text-left text-[11px] text-purple-400/60 hover:text-purple-400/80 transition mt-2"
            >
              + Add hypothesis...
            </button>
          )}
        </div>

        {/* Refine goal card */}
        <div className="card p-4">
          <div className="flex items-center gap-2 mb-2">
            <div className="w-7 h-7 rounded-lg bg-amber-500/10 flex items-center justify-center">
              <span className="text-xs text-amber-400 font-bold">RG</span>
            </div>
            <div>
              <h3 className="text-xs font-semibold text-white/70">Refine Goal</h3>
              <p className="text-[10px] text-white/25">Adjust the research direction mid-flight</p>
            </div>
          </div>
          {interventionForm === 'refine' ? (
            <RefineGoalForm
              loading={interventionLoading}
              currentGoal={goal}
              onSubmit={onRefineGoal}
              onCancel={function () { onOpenForm(null) }}
            />
          ) : (
            <button
              onClick={function () { onOpenForm('refine') }}
              className="w-full text-left text-[11px] text-amber-400/60 hover:text-amber-400/80 transition mt-2"
            >
              + Modify goal...
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

// ════════════════════════════════════════════════
//  Inline Intervention Forms
// ════════════════════════════════════════════════

function FeedbackForm({ loading, onSubmit, onCancel }) {
  const [text, setText] = useState('')

  return (
    <div className="mt-3 space-y-2">
      <textarea
        value={text}
        onChange={function (e) { setText(e.target.value) }}
        placeholder="Your feedback for the pipeline..."
        rows={3}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-cyan-400/30 transition"
        autoFocus
      />
      <div className="flex items-center gap-2">
        <button
          onClick={function () { onSubmit(text) }}
          disabled={loading || !text.trim()}
          className="px-3 py-1.5 rounded-lg bg-cyan-500/20 border border-cyan-500/30 text-cyan-400 text-[10px] font-semibold hover:bg-cyan-500/30 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          {loading ? 'Sending...' : 'Send Feedback'}
        </button>
        <button
          onClick={onCancel}
          className="px-3 py-1.5 rounded-lg text-white/30 text-[10px] hover:text-white/50 transition"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}

function HypothesisForm({ loading, onSubmit, onCancel }) {
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [rationale, setRationale] = useState('')
  const [proposal, setProposal] = useState('')

  function handleSubmit() {
    onSubmit(title, description, rationale, proposal)
  }

  return (
    <div className="mt-3 space-y-2">
      <input
        value={title}
        onChange={function (e) { setTitle(e.target.value) }}
        placeholder="Hypothesis title"
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 focus:outline-none focus:border-purple-400/30 transition"
        autoFocus
      />
      <textarea
        value={description}
        onChange={function (e) { setDescription(e.target.value) }}
        placeholder="Description"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition"
      />
      <textarea
        value={rationale}
        onChange={function (e) { setRationale(e.target.value) }}
        placeholder="Rationale (why this hypothesis?)"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition"
      />
      <textarea
        value={proposal}
        onChange={function (e) { setProposal(e.target.value) }}
        placeholder="Experimental proposal"
        rows={2}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-purple-400/30 transition"
      />
      <div className="flex items-center gap-2">
        <button
          onClick={handleSubmit}
          disabled={loading || !title.trim()}
          className="px-3 py-1.5 rounded-lg bg-purple-500/20 border border-purple-500/30 text-purple-400 text-[10px] font-semibold hover:bg-purple-500/30 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          {loading ? 'Injecting...' : 'Inject Hypothesis'}
        </button>
        <button
          onClick={onCancel}
          className="px-3 py-1.5 rounded-lg text-white/30 text-[10px] hover:text-white/50 transition"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}

function RefineGoalForm({ loading, currentGoal, onSubmit, onCancel }) {
  const [text, setText] = useState(currentGoal || '')

  return (
    <div className="mt-3 space-y-2">
      <textarea
        value={text}
        onChange={function (e) { setText(e.target.value) }}
        placeholder="Refined research goal..."
        rows={3}
        className="w-full bg-white/[0.03] border border-white/[0.08] rounded-lg text-[11px] text-white/80 placeholder:text-white/15 px-3 py-2 resize-none focus:outline-none focus:border-amber-400/30 transition"
        autoFocus
      />
      <div className="flex items-center gap-2">
        <button
          onClick={function () { onSubmit(text) }}
          disabled={loading || !text.trim() || text.trim() === currentGoal}
          className="px-3 py-1.5 rounded-lg bg-amber-500/20 border border-amber-500/30 text-amber-400 text-[10px] font-semibold hover:bg-amber-500/30 transition disabled:opacity-30 disabled:cursor-not-allowed"
        >
          {loading ? 'Refining...' : 'Refine Goal'}
        </button>
        <button
          onClick={onCancel}
          className="px-3 py-1.5 rounded-lg text-white/30 text-[10px] hover:text-white/50 transition"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}
