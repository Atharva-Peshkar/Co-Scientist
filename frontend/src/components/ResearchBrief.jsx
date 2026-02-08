import React, { useState } from 'react'
import {
  Rocket,
  Sparkles,
  BookOpen,
  FlaskConical,
  Brain,
  Cpu,
  ChevronRight,
} from 'lucide-react'

const EXAMPLES = [
  {
    icon: BookOpen,
    title: 'Attention Efficiency',
    goal: 'Investigate whether lightweight channel-attention mechanisms can improve classification accuracy on small vision benchmarks while maintaining <200K parameters',
  },
  {
    icon: FlaskConical,
    title: 'Protein Pre-training',
    goal: 'Explore novel self-supervised pre-training objectives for protein structure prediction that outperform existing contrastive approaches',
  },
  {
    icon: Brain,
    title: 'Sim-to-Real Transfer',
    goal: 'Design a reinforcement learning curriculum that enables sample-efficient transfer from simulation to real-world robotic manipulation',
  },
  {
    icon: Cpu,
    title: 'Sparse Inference',
    goal: 'Analyze whether mixture-of-experts architectures can achieve comparable performance to dense transformers with 10x fewer FLOPs at inference',
  },
]

export default function ResearchBrief({ onStart }) {
  const [goal, setGoal] = useState('')
  const [constraints, setConstraints] = useState('')
  const [showConstraints, setShowConstraints] = useState(false)

  function handleSubmit(e) {
    e.preventDefault()
    if (!goal.trim()) return
    const parsedConstraints = constraints.trim()
      ? { notes: constraints.trim() }
      : {}
    onStart(goal.trim(), parsedConstraints)
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e)
    }
  }

  return (
    <div className="flex-1 flex items-center justify-center relative overflow-hidden">
      {/* Animated gradient orbs */}
      <div className="gradient-bg">
        <div className="gradient-orb orb-1" />
        <div className="gradient-orb orb-2" />
        <div className="gradient-orb orb-3" />
      </div>

      <div className="relative z-10 w-full max-w-2xl mx-auto px-6">
        {/* Badge + heading */}
        <div className="text-center mb-10">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.04] border border-white/[0.06] mb-6">
            <Sparkles size={12} className="text-cyan-400" />
            <span className="text-[11px] font-medium text-white/50 tracking-wide uppercase">
              Autonomous Research
            </span>
          </div>

          <h1 className="text-4xl md:text-5xl font-bold tracking-tight mb-4">
            <span className="bg-gradient-to-r from-cyan-300 via-purple-300 to-pink-300 bg-clip-text text-transparent">
              What should we investigate?
            </span>
          </h1>

          <p className="text-sm text-white/30 max-w-lg mx-auto leading-relaxed">
            Describe your research question. The pipeline will search literature,
            generate hypotheses, run experiments on GPU, and write a publishable paper.
          </p>
        </div>

        {/* Input form */}
        <form onSubmit={handleSubmit} className="space-y-3">
          <div className="glass-input rounded-2xl p-1">
            <textarea
              value={goal}
              onChange={function (e) { setGoal(e.target.value) }}
              onKeyDown={handleKeyDown}
              placeholder="Describe your research goal..."
              rows={4}
              className="w-full bg-transparent text-sm text-white/90 placeholder:text-white/20 px-4 py-3 resize-none focus:outline-none leading-relaxed"
            />

            <div className="flex items-center justify-between px-3 pb-2">
              <button
                type="button"
                onClick={function () { setShowConstraints(function (prev) { return !prev }) }}
                className="text-[11px] text-white/25 hover:text-white/50 transition flex items-center gap-1"
              >
                <ChevronRight
                  size={10}
                  className={`transition-transform duration-200 ${showConstraints ? 'rotate-90' : ''}`}
                />
                Constraints
              </button>

              <button
                type="submit"
                disabled={!goal.trim()}
                className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-purple-500 text-white text-xs font-semibold hover:opacity-90 transition disabled:opacity-30 disabled:cursor-not-allowed shadow-lg shadow-cyan-500/10"
              >
                <Rocket size={13} />
                Launch Research
              </button>
            </div>
          </div>

          {/* Expandable constraints */}
          {showConstraints && (
            <div className="glass-input rounded-xl">
              <textarea
                value={constraints}
                onChange={function (e) { setConstraints(e.target.value) }}
                placeholder="Optional constraints: budget, hardware, time limits, specific methods to use or avoid..."
                rows={2}
                className="w-full bg-transparent text-xs text-white/70 placeholder:text-white/15 px-4 py-3 resize-none focus:outline-none"
              />
            </div>
          )}
        </form>

        {/* Example research goals */}
        <div className="mt-8">
          <p className="text-[10px] text-white/15 uppercase tracking-widest font-medium mb-3 text-center">
            Example Research Goals
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {EXAMPLES.map(function (example) {
              const Icon = example.icon

              return (
                <button
                  key={example.title}
                  onClick={function () { setGoal(example.goal) }}
                  className="text-left p-3 rounded-xl bg-white/[0.02] border border-white/[0.04] hover:border-white/[0.1] hover:bg-white/[0.04] transition group"
                >
                  <div className="flex items-start gap-2.5">
                    <div className="w-6 h-6 rounded-md bg-white/[0.04] flex items-center justify-center shrink-0 mt-0.5 group-hover:bg-cyan-400/10 transition">
                      <Icon
                        size={12}
                        className="text-white/20 group-hover:text-cyan-400/70 transition"
                      />
                    </div>
                    <div className="min-w-0">
                      <span className="text-[10px] font-semibold text-white/40 group-hover:text-white/60 transition block mb-0.5">
                        {example.title}
                      </span>
                      <span className="text-[11px] text-white/25 leading-relaxed group-hover:text-white/45 transition line-clamp-2 block">
                        {example.goal}
                      </span>
                    </div>
                  </div>
                </button>
              )
            })}
          </div>
        </div>
      </div>
    </div>
  )
}
