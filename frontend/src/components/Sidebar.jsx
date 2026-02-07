import React, { useState, useEffect } from 'react'
import { 
  Plus, 
  History, 
  Settings, 
  HelpCircle, 
  ChevronLeft,
  ChevronRight,
  Folder,
  FileText,
  Trash2,
  CheckCircle,
  Loader
} from 'lucide-react'

function Sidebar({ onSelectRun, activeRunId, onNewResearch }) {
  const [isCollapsed, setIsCollapsed] = useState(false)
  const [recentRuns, setRecentRuns] = useState([])

  useEffect(() => {
    fetch('/api/runs').then(r => r.json()).then(data => {
      const mapped = (data.runs || []).map(r => ({
        id: r.run_id,
        title: (r.prompt || r.run_id || '').slice(0, 50) || r.run_id,
        status: r.status,
        has_pdf: r.has_pdf,
        has_logs: r.has_logs || (r.logs && r.logs.length > 0),
      }))
      setRecentRuns(mapped)
    }).catch(() => {})
  }, [activeRunId])

  return (
    <div 
      className={`bg-black/40 backdrop-blur-xl border-r border-white/5 flex flex-col transition-all duration-300
                 ${isCollapsed ? 'w-14' : 'w-64'}`}
    >
      {/* Header */}
      <div className="p-3 border-b border-white/5 flex items-center justify-between">
        {!isCollapsed && (
          <button onClick={onNewResearch} className="flex-1 flex items-center gap-2 px-3 py-2 rounded-lg border border-white/10 
                           hover:bg-white/5 transition-colors text-sm text-white">
            <Plus className="w-4 h-4" />
            New Research
          </button>
        )}
        <button 
          onClick={() => setIsCollapsed(!isCollapsed)}
          className={`p-2 rounded-lg hover:bg-white/5 transition-colors text-white/60
                     ${isCollapsed ? 'mx-auto' : 'ml-2'}`}
        >
          {isCollapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
        </button>
      </div>

      {/* Recent runs */}
      <div className="flex-1 overflow-y-auto p-2">
        {!isCollapsed && (
          <>
            <p className="text-xs text-white/40 px-2 py-2 flex items-center gap-2">
              <History className="w-3 h-3" />
              Recent Research
            </p>
            <div className="space-y-1">
              {recentRuns.map((run) => {
                const isActive = run.id === activeRunId
                const StatusIcon = run.status === 'running' ? Loader : 
                                   run.status === 'completed' ? CheckCircle : FileText
                return (
                  <button
                    key={run.id}
                    onClick={() => onSelectRun && onSelectRun(run.id)}
                    className={`w-full flex items-start gap-2 px-2 py-2 rounded-lg 
                             transition-colors text-left group
                             ${isActive ? 'bg-violet-500/20 border border-violet-500/30' : 'hover:bg-white/5'}`}
                  >
                    <StatusIcon className={`w-4 h-4 mt-0.5 flex-shrink-0 ${isActive ? 'text-violet-400' : 'text-white/40'} ${run.status === 'running' ? 'animate-spin' : ''}`} />
                    <div className="flex-1 min-w-0">
                      <p className={`text-sm truncate ${isActive ? 'text-violet-300' : 'text-white'}`}>{run.title}</p>
                      <p className="text-xs text-white/40">{run.id}</p>
                    </div>
                  </button>
                )
              })}
            </div>
          </>
        )}

        {isCollapsed && (
          <div className="flex flex-col items-center gap-2 py-2">
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="New Research">
              <Plus className="w-5 h-5" />
            </button>
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="History">
              <History className="w-5 h-5" />
            </button>
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="Outputs">
              <Folder className="w-5 h-5" />
            </button>
          </div>
        )}
      </div>

      {/* Footer */}
      <div className="p-2 border-t border-white/5">
        {!isCollapsed ? (
          <div className="flex items-center gap-2">
            <button className="flex-1 flex items-center gap-2 px-3 py-2 rounded-lg hover:bg-white/5 
                             transition-colors text-sm text-white/60">
              <Settings className="w-4 h-4" />
              Settings
            </button>
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="Help">
              <HelpCircle className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2">
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="Settings">
              <Settings className="w-5 h-5" />
            </button>
            <button className="p-2 rounded-lg hover:bg-white/5 text-white/60" title="Help">
              <HelpCircle className="w-5 h-5" />
            </button>
          </div>
        )}
      </div>
    </div>
  )
}

export default Sidebar
