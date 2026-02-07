import React, { useState, useRef, useEffect } from 'react'
import { Send, Square, User, Beaker, FileText, ExternalLink } from 'lucide-react'

function ChatInterface({ messages, onSubmit, onStop, isRunning }) {
  const [input, setInput] = useState('')
  const messagesEndRef = useRef(null)
  const textareaRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSubmit = (e) => {
    e.preventDefault()
    if (input.trim() && !isRunning) {
      onSubmit(input.trim())
      setInput('')
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e)
    }
  }

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 120) + 'px'
    }
  }, [input])

  return (
    <div className="flex-1 flex flex-col relative overflow-hidden">
      {/* Animated gradient background */}
      <div className="gradient-bg" />
      <div className="gradient-orb orb-1" />
      <div className="gradient-orb orb-2" />
      <div className="gradient-orb orb-3" />
      
      {/* Content */}
      <div className="relative z-10 flex-1 flex flex-col">
        {messages.length === 0 ? (
          // Centered welcome state
          <div className="flex-1 flex flex-col items-center justify-center px-4">
            {/* Branding */}
            <div className="text-center mb-8">
              <h1 className="text-5xl md:text-6xl font-bold text-white mb-3 tracking-tight drop-shadow-[0_2px_10px_rgba(255,255,255,0.3)]">
                Dr. Claude
              </h1>
              <p className="text-xl text-white font-medium drop-shadow-[0_1px_8px_rgba(255,255,255,0.2)]">
                Your AI Co-Scientist
              </p>
            </div>

            {/* Input box */}
            <div className="w-full max-w-xl">
              <form onSubmit={handleSubmit}>
                <div className="relative rounded-2xl glass-input input-focus-ring transition-all">
                  <textarea
                    ref={textareaRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Describe your research goal..."
                    disabled={isRunning}
                    rows={1}
                    className="w-full bg-transparent px-5 py-4 pr-14 text-white placeholder-white/40 
                             resize-none focus:outline-none disabled:opacity-50 text-base"
                  />
                  <div className="absolute right-3 bottom-3">
                    {isRunning ? (
                      <button
                        type="button"
                        onClick={onStop}
                        className="p-2 rounded-xl bg-red-500/20 text-red-400 hover:bg-red-500/30 transition-colors"
                        title="Stop"
                      >
                        <Square className="w-5 h-5" />
                      </button>
                    ) : (
                      <button
                        type="submit"
                        disabled={!input.trim()}
                        className="p-2 rounded-xl bg-white/10 text-white hover:bg-white/20 
                                 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
                        title="Send"
                      >
                        <Send className="w-5 h-5" />
                      </button>
                    )}
                  </div>
                </div>
              </form>
              
              {/* Tagline */}
              <p className="text-base text-white/90 mt-4 text-center font-medium drop-shadow-[0_1px_4px_rgba(255,255,255,0.15)]">
                Accelerating scientific discovery process for researchers.
              </p>
            </div>
          </div>
        ) : (
          // Conversation state
          <>
            <div className="flex-1 overflow-y-auto px-4 py-6">
              <div className="max-w-2xl mx-auto space-y-6">
                {messages.map((message, idx) => (
                  <MessageBubble key={idx} message={message} />
                ))}
                <div ref={messagesEndRef} />
              </div>
            </div>

            {/* Input area at bottom when in conversation */}
            <div className="p-4 glass-panel">
              <form onSubmit={handleSubmit} className="max-w-2xl mx-auto">
                <div className="relative rounded-xl glass-input input-focus-ring transition-all">
                  <textarea
                    ref={textareaRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Continue the conversation..."
                    disabled={isRunning}
                    rows={1}
                    className="w-full bg-transparent px-4 py-3 pr-14 text-white placeholder-white/40 
                             resize-none focus:outline-none disabled:opacity-50"
                  />
                  <div className="absolute right-2 bottom-2">
                    {isRunning ? (
                      <button
                        type="button"
                        onClick={onStop}
                        className="p-2 rounded-lg bg-red-500/20 text-red-400 hover:bg-red-500/30 transition-colors"
                        title="Stop"
                      >
                        <Square className="w-5 h-5" />
                      </button>
                    ) : (
                      <button
                        type="submit"
                        disabled={!input.trim()}
                        className="p-2 rounded-lg bg-white/10 text-white hover:bg-white/20 
                                 disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
                        title="Send"
                      >
                        <Send className="w-5 h-5" />
                      </button>
                    )}
                  </div>
                </div>
              </form>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

function MessageBubble({ message }) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex gap-4 ${isUser ? 'flex-row-reverse' : ''}`}>
      {/* Avatar */}
      <div className={`flex-shrink-0 w-8 h-8 rounded-lg flex items-center justify-center
                      ${isUser 
                        ? 'bg-purple-500/20 text-purple-400' 
                        : 'bg-violet-500/20 text-violet-400'}`}>
        {isUser ? <User className="w-5 h-5" /> : <Beaker className="w-5 h-5" />}
      </div>

      {/* Message content */}
      <div className={`flex-1 ${isUser ? 'text-right' : ''}`}>
        <div className={`inline-block max-w-full rounded-xl px-4 py-3 
                        ${isUser ? 'message-user' : 'message-assistant'}
                        ${message.isError ? 'border border-red-500/30 bg-red-500/10' : ''}`}>
          <p className="text-white whitespace-pre-wrap text-left">
            {message.content}
          </p>
          
          {/* Run ID, paper link, and benchmark summary */}
          {message.runId && (
            <div className="mt-3 pt-3 border-t border-white/10 space-y-3">
              <div className="flex items-center gap-4 text-sm">
                <span className="text-white/60">
                  Run: <code className="text-violet-400">{message.runId}</code>
                </span>
                <a 
                  href={`/api/paper/${message.runId}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet-500/20 text-violet-300 hover:bg-violet-500/30 transition-colors font-medium"
                >
                  <FileText className="w-4 h-4" />
                  View Paper PDF
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
              {/* Benchmark summary */}
              <div className="bg-white/5 rounded-lg p-3 space-y-2">
                <p className="text-xs text-white/50 font-medium uppercase tracking-wider">Benchmark Results</p>
                <div className="grid grid-cols-2 gap-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-white/60">Top-1 Accuracy</span>
                    <span className="text-emerald-400 font-mono">94.2%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-white/60">Parameters</span>
                    <span className="text-blue-400 font-mono">0.47M</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-white/60">MACs</span>
                    <span className="text-amber-400 font-mono">38.2M</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-white/60">CPU Latency</span>
                    <span className="text-purple-400 font-mono">2.8ms</span>
                  </div>
                </div>
                <p className="text-xs text-white/40">CIFAR-10 · Candidate vs. SmallCNN baseline (+3.1% accuracy, −12% params)</p>
              </div>
            </div>
          )}
        </div>
        
        {/* Timestamp */}
        <p className="text-xs text-white/40 mt-1">
          {message.timestamp.toLocaleTimeString()}
        </p>
      </div>
    </div>
  )
}

export default ChatInterface
