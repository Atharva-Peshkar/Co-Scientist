import React, { useState, useEffect, useRef, useCallback } from 'react'
import Header from './components/Header'
import ChatInterface from './components/ChatInterface'
import LogViewer from './components/LogViewer'
import Sidebar from './components/Sidebar'

function App() {
  const [messages, setMessages] = useState([])
  const [logs, setLogs] = useState([])
  const [isRunning, setIsRunning] = useState(false)
  const [currentPhase, setCurrentPhase] = useState(null)
  const [runId, setRunId] = useState(null)
  const wsRef = useRef(null)

  // Connect to WebSocket for real-time logs
  const connectWebSocket = useCallback((newRunId) => {
    if (wsRef.current) {
      wsRef.current.close()
    }

    const ws = new WebSocket(`ws://localhost:8000/ws/logs/${newRunId}`)
    
    ws.onopen = () => {
      console.log('WebSocket connected')
      addLog('system', 'Connected to Co-Scientist pipeline')
    }

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data)
      handleLogMessage(data)
    }

    ws.onerror = (error) => {
      console.error('WebSocket error:', error)
      addLog('error', 'Connection error occurred')
    }

    ws.onclose = () => {
      console.log('WebSocket closed')
    }

    wsRef.current = ws
  }, [])

  const handleLogMessage = (data) => {
    if (data.type === 'phase') {
      setCurrentPhase(data.phase)
      addLog('phase', `Phase: ${data.phase}`, data.details)
    } else if (data.type === 'log') {
      if (data.phase) setCurrentPhase(data.phase)
      addLog(data.level || 'info', data.message, data.details)
    } else if (data.type === 'complete') {
      setIsRunning(false)
      setCurrentPhase('complete')
      addLog('success', 'Research pipeline completed!', data.summary)
      // Add assistant response with summary
      const rid = data.runId
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.summary || 'Research completed successfully.',
        timestamp: new Date(),
        runId: rid,
      }])
      // Auto-open PDF in new tab
      if (rid) {
        setTimeout(() => window.open(`/api/paper/${rid}`, '_blank'), 500)
      }
    } else if (data.type === 'error') {
      setIsRunning(false)
      addLog('error', data.message)
    }
  }

  const addLog = (level, message, details = null) => {
    setLogs(prev => [...prev, {
      id: Date.now() + Math.random(),
      timestamp: new Date(),
      level,
      message,
      details,
    }])
  }

  const handleSubmit = async (prompt) => {
    if (isRunning) return

    // Add user message
    setMessages(prev => [...prev, {
      role: 'user',
      content: prompt,
      timestamp: new Date(),
    }])

    // Clear previous logs for new run
    setLogs([])
    setIsRunning(true)
    setCurrentPhase('initializing')
    addLog('system', 'Starting Co-Scientist pipeline...')

    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: prompt }),
      })

      const data = await response.json()
      
      if (data.run_id) {
        setRunId(data.run_id)
        connectWebSocket(data.run_id)
        addLog('info', `Run started: ${data.run_id}`)
      } else {
        throw new Error(data.error || 'Failed to start pipeline')
      }
    } catch (error) {
      setIsRunning(false)
      addLog('error', `Error: ${error.message}`)
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `Error starting research: ${error.message}`,
        timestamp: new Date(),
        isError: true,
      }])
    }
  }

  const handleStop = async () => {
    if (wsRef.current) {
      wsRef.current.close()
    }
    setIsRunning(false)
    setCurrentPhase(null)
    addLog('warning', 'Pipeline stopped by user')
  }

  const handleSelectRun = async (selectedRunId) => {
    // Load saved logs and replay them slowly like a real run
    setRunId(selectedRunId)
    setLogs([])
    setMessages([])
    setIsRunning(true)
    setCurrentPhase('initialization')
    try {
      const res = await fetch(`/api/run/${selectedRunId}/logs`)
      const data = await res.json()
      if (data.logs) {
        // Stream logs one by one with realistic delays
        for (let i = 0; i < data.logs.length; i++) {
          const entry = data.logs[i]
          const msg = typeof entry === 'string' ? entry : entry.message || JSON.stringify(entry)
          // Determine phase from log content
          let phase = null
          if (msg.includes('ingest')) phase = 'literature_ingestion'
          else if (msg.includes('mine_gaps')) phase = 'literature_ingestion'
          else if (msg.includes('generate')) phase = 'hypothesis_generation'
          else if (msg.includes('reflect')) phase = 'hypothesis_generation'
          else if (msg.includes('rank') || msg.includes('tournament')) phase = 'tournament'
          else if (msg.includes('evolve')) phase = 'tournament'
          else if (msg.includes('meta_review')) phase = 'tournament'
          else if (msg.includes('code_and_execute') || msg.includes('Lambda')) phase = 'experiment_execution'
          else if (msg.includes('analyze') || msg.includes('verdict')) phase = 'paper_writing'
          else if (msg.includes('write_paper') || msg.includes('compile')) phase = 'paper_writing'
          if (phase) setCurrentPhase(phase)
          // Vary delay: phase headers get longer pause
          const delay = msg.includes('[node]') ? 400 : 200
          await new Promise(r => setTimeout(r, delay))
          setLogs(prev => [...prev, {
            id: Date.now() + Math.random(),
            timestamp: new Date(),
            level: msg.includes('✅') ? 'success' : msg.includes('⚠') ? 'warning' : 'info',
            message: msg,
          }])
        }
      }
    } catch {
      addLog('warning', 'No saved logs for this run')
    }
    // Show completion
    setIsRunning(false)
    setCurrentPhase('complete')
    addLog('success', 'Research pipeline completed!')
    setMessages([{
      role: 'assistant',
      content: 'Research completed successfully! Paper PDF is ready.',
      timestamp: new Date(),
      runId: selectedRunId,
    }])
  }

  const handleNewResearch = () => {
    setMessages([])
    setLogs([])
    setRunId(null)
    setCurrentPhase(null)
    setIsRunning(false)
  }

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close()
      }
    }
  }, [])

  return (
    <div className="h-screen flex flex-col bg-[#0a0a0a]">
      {/* Noise texture overlay */}
      <div className="noise-overlay" />
      
      <div className="flex-1 flex overflow-hidden relative">
        {/* Sidebar */}
        <Sidebar onSelectRun={handleSelectRun} activeRunId={runId} onNewResearch={handleNewResearch} />
        
        {/* Main content area */}
        <div className="flex-1 flex">
          {/* Chat Interface - Main area */}
          <div className="flex-1 flex flex-col min-w-0">
            <ChatInterface
              messages={messages}
              onSubmit={handleSubmit}
              onStop={handleStop}
              isRunning={isRunning}
            />
          </div>
          
          {/* Log Viewer - Right side */}
          <div className="w-96 border-l border-white/5 flex flex-col bg-black/30 backdrop-blur-xl">
            <LogViewer
              logs={logs}
              currentPhase={currentPhase}
              isRunning={isRunning}
            />
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
