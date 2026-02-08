import React, { useState, useEffect, useRef, useCallback } from 'react'
import CommandBar from './components/CommandBar'
import ResearchBrief from './components/ResearchBrief'
import PipelineView from './components/PipelineView'
import HypothesisArena from './components/HypothesisArena'
import ActivityFeed from './components/ActivityFeed'
import RunsSidebar from './components/RunsSidebar'
import CostTracker from './components/CostTracker'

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

export default function App() {
  const [view, setView] = useState('idle') // idle | running | complete
  const [logs, setLogs] = useState([])
  const [currentPhase, setCurrentPhase] = useState(null)
  const [progress, setProgress] = useState(0)
  const [runId, setRunId] = useState(null)
  const [goal, setGoal] = useState('')
  const [hypotheses, setHypotheses] = useState([])
  const [matches, setMatches] = useState([])
  const [elapsedSec, setElapsedSec] = useState(0)
  const [tokenCost, setTokenCost] = useState(0)
  const [llmCalls, setLlmCalls] = useState(0)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [paperReady, setPaperReady] = useState(false)
  const wsRef = useRef(null)
  const timerRef = useRef(null)
  const startTime = useRef(null)

  const addLog = useCallback((level, message, details = null) => {
    setLogs(prev => [...prev.slice(-500), {
      id: Date.now() + Math.random(),
      ts: new Date(),
      level,
      message,
      details,
    }])
  }, [])

  const parseHypotheses = useCallback((msg) => {
    // Extract hypothesis info from log messages
    if (msg.includes('Generated') && msg.includes('hypotheses')) {
      const m = msg.match(/Generated (\d+) hypotheses/)
      if (m) setHypotheses(prev => [...prev, ...Array(parseInt(m[1])).fill(null).map((_, i) => ({
        id: `h-${Date.now()}-${i}`,
        title: `Hypothesis ${prev.length + i + 1}`,
        mu: 25.0, sigma: 8.333, elo: 1200, status: 'pending',
      }))])
    }
    if (msg.includes('Parsed') && msg.includes('hypotheses from LLM')) {
      const m = msg.match(/Parsed (\d+) hypotheses/)
      if (m) {
        const count = parseInt(m[1])
        setHypotheses(prev => {
          if (prev.length >= count) return prev
          return [...prev, ...Array(count - prev.length).fill(null).map((_, i) => ({
            id: `h-${Date.now()}-${i}`,
            title: `Hypothesis ${prev.length + i + 1}`,
            mu: 25.0, sigma: 8.333, elo: 1200, status: 'pending',
          }))]
        })
      }
    }
    // Parse tournament match results
    const matchPat = /Match: (.{1,40}) vs (.{1,40}) .+ A: .+=(.+?) .+=(.+?) \| B: .+=(.+?) .+=(.+)/
    const mm = msg.match(matchPat)
    if (mm) {
      setMatches(prev => [...prev, { a: mm[1].trim(), b: mm[2].trim() }])
      // Update hypothesis scores from match logs
      const muA = parseFloat(msg.match(/A: .*?(\d+\.\d)/)?.[1] || '25')
      const muB = parseFloat(msg.match(/B: .*?(\d+\.\d)/)?.[1] || '25')
      setHypotheses(prev => prev.map(h => {
        if (h.title.includes(mm[1].trim().slice(0, 15))) return { ...h, mu: muA }
        if (h.title.includes(mm[2].trim().slice(0, 15))) return { ...h, mu: muB }
        return h
      }))
    }
  }, [])

  const handleLogMessage = useCallback((data) => {
    if (data.type === 'phase') {
      setCurrentPhase(data.phase)
      setProgress(data.progress || 0)
      addLog('phase', `Phase: ${data.phase}`)
    } else if (data.type === 'log') {
      const phase = data.phase || null
      if (phase) {
        setCurrentPhase(phase)
        setProgress(data.progress || progress)
      }
      const level = data.level || 'info'
      addLog(level, data.message)
      parseHypotheses(data.message || '')
      // Track LLM calls
      if (data.message?.includes('HTTP Request: POST')) {
        setLlmCalls(prev => prev + 1)
        setTokenCost(prev => prev + 0.003) // rough estimate per call
      }
    } else if (data.type === 'complete') {
      setView('complete')
      setCurrentPhase('complete')
      setProgress(1)
      setPaperReady(true)
      clearInterval(timerRef.current)
      addLog('success', 'Research pipeline completed!')
    } else if (data.type === 'error') {
      addLog('error', data.message)
    }
  }, [addLog, parseHypotheses, progress])

  const connectWebSocket = useCallback((newRunId) => {
    if (wsRef.current) wsRef.current.close()
    const ws = new WebSocket(`ws://localhost:8000/ws/logs/${newRunId}`)
    ws.onopen = () => addLog('system', 'Connected to pipeline')
    ws.onmessage = (e) => handleLogMessage(JSON.parse(e.data))
    ws.onerror = () => addLog('error', 'Connection error')
    ws.onclose = () => {}
    wsRef.current = ws
  }, [addLog, handleLogMessage])

  const handleStart = async (researchGoal, constraints) => {
    setGoal(researchGoal)
    setLogs([])
    setHypotheses([])
    setMatches([])
    setLlmCalls(0)
    setTokenCost(0)
    setPaperReady(false)
    setView('running')
    setCurrentPhase('initializing')
    setProgress(0)
    startTime.current = Date.now()
    setElapsedSec(0)
    timerRef.current = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - startTime.current) / 1000))
    }, 1000)
    addLog('system', 'Launching Co-Scientist pipeline...')

    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: researchGoal, constraints }),
      })
      const data = await res.json()
      if (data.run_id) {
        setRunId(data.run_id)
        connectWebSocket(data.run_id)
        addLog('info', `Run ${data.run_id} started`)
      } else {
        throw new Error(data.error || 'Failed to start')
      }
    } catch (err) {
      setView('idle')
      clearInterval(timerRef.current)
      addLog('error', `Launch failed: ${err.message}`)
    }
  }

  const handleStop = async () => {
    if (runId) {
      try { await fetch(`/api/run/${runId}`, { method: 'DELETE' }) } catch {}
    }
    if (wsRef.current) wsRef.current.close()
    clearInterval(timerRef.current)
    setView('idle')
    setCurrentPhase(null)
    addLog('warning', 'Pipeline stopped by user')
  }

  const handleSelectRun = async (selectedRunId) => {
    setRunId(selectedRunId)
    setLogs([])
    setHypotheses([])
    setView('running')
    setCurrentPhase('initializing')
    startTime.current = Date.now()
    setElapsedSec(0)
    timerRef.current = setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - startTime.current) / 1000))
    }, 1000)
    try {
      const res = await fetch(`/api/run/${selectedRunId}/logs`)
      const data = await res.json()
      if (data.logs) {
        for (const entry of data.logs) {
          const msg = typeof entry === 'string' ? entry : entry.message || ''
          await new Promise(r => setTimeout(r, 100))
          addLog('info', msg)
          parseHypotheses(msg)
        }
      }
    } catch { addLog('warning', 'No saved logs') }
    clearInterval(timerRef.current)
    setView('complete')
    setCurrentPhase('complete')
    setProgress(1)
    setPaperReady(true)
  }

  const handleNewResearch = () => {
    setView('idle')
    setLogs([])
    setHypotheses([])
    setMatches([])
    setRunId(null)
    setCurrentPhase(null)
    setProgress(0)
    setPaperReady(false)
  }

  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close()
      clearInterval(timerRef.current)
    }
  }, [])

  return (
    <div className="h-screen flex flex-col bg-[#060609] overflow-hidden">
      <div className="noise-overlay" />

      {/* Command Bar */}
      <CommandBar
        isRunning={view === 'running'}
        currentPhase={currentPhase}
        progress={progress}
        onStop={handleStop}
        onToggleSidebar={() => setSidebarOpen(!sidebarOpen)}
        paperReady={paperReady}
        runId={runId}
      />

      <div className="flex-1 flex overflow-hidden">
        {/* Sidebar */}
        <RunsSidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          onSelectRun={handleSelectRun}
          activeRunId={runId}
          onNewResearch={handleNewResearch}
        />

        {/* Main Content */}
        <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
          {view === 'idle' && (
            <ResearchBrief onStart={handleStart} />
          )}

          {(view === 'running' || view === 'complete') && (
            <div className="flex-1 flex flex-col overflow-hidden">
              {/* Pipeline visualization */}
              <PipelineView
                currentPhase={currentPhase}
                progress={progress}
              />

              {/* Hypothesis arena */}
              <div className="flex-1 overflow-auto px-6 pb-4">
                <HypothesisArena
                  hypotheses={hypotheses}
                  matches={matches}
                  isComplete={view === 'complete'}
                  paperReady={paperReady}
                  runId={runId}
                  goal={goal}
                />
              </div>
            </div>
          )}
        </div>

        {/* Activity Feed */}
        {(view === 'running' || view === 'complete') && (
          <div className="w-80 xl:w-96 border-l border-white/[0.04] flex flex-col bg-black/20">
            <ActivityFeed
              logs={logs}
              currentPhase={currentPhase}
              isRunning={view === 'running'}
            />
          </div>
        )}
      </div>

      {/* Cost Tracker */}
      {(view === 'running' || view === 'complete') && (
        <CostTracker
          elapsedSec={elapsedSec}
          llmCalls={llmCalls}
          tokenCost={tokenCost}
          progress={progress}
          isRunning={view === 'running'}
          hypothesisCount={hypotheses.length}
          matchCount={matches.length}
        />
      )}
    </div>
  )
}
