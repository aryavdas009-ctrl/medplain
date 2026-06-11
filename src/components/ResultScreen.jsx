import { useState, useEffect } from 'react'
import Spinner from './Spinner.jsx'
import { savePaper, removePaper, isSaved } from '../utils/storage.js'
import { fetchAbstract } from '../utils/pubmed.js'

const DIFFICULTIES = ['simple', 'intermediate', 'advanced']

const SECTION_LABELS = ['Research Question', 'Key Findings', 'Main Limitation', 'Why It Matters']

function parseSummary(text) {
  const sections = {}
  SECTION_LABELS.forEach(label => {
    const regex = new RegExp(`\\*{0,2}${label}\\*{0,2}[:\\s]*([\\s\\S]*?)(?=\\*{0,2}(?:${SECTION_LABELS.join('|')})\\*{0,2}[:\\s]|$)`, 'i')
    const match = text.match(regex)
    if (match) sections[label] = match[1].trim()
  })
  return sections
}

export default function ResultScreen({ paper, onBack }) {
  const [difficulty, setDifficulty] = useState('simple')
  const [abstract, setAbstract] = useState(null)
  const [summary, setSummary] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [saved, setSaved] = useState(false)

  useEffect(() => {
    setSaved(isSaved(paper.id, difficulty))
  }, [paper.id, difficulty])

  useEffect(() => {
    load()
  }, [paper.id, difficulty])

  async function load() {
    setLoading(true)
    setError(null)
    setSummary(null)
    try {
      let abs = abstract
      if (!abs) {
        abs = await fetchAbstract(paper.id)
        if (!abs) throw new Error('No abstract available for this paper.')
        setAbstract(abs)
      }
      const res = await fetch('/api/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ abstract: abs, difficulty })
      })
      if (!res.ok) {
        const data = await res.json().catch(() => ({}))
        throw new Error(data.error || 'Server error')
      }
      const data = await res.json()
      setSummary(data.summary)
      setSaved(isSaved(paper.id, difficulty))
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  function handleDifficulty(level) {
    if (level === difficulty) return
    setAbstract(null)
    setDifficulty(level)
  }

  function handleSave() {
    if (saved) {
      removePaper(paper.id, difficulty)
      setSaved(false)
    } else {
      savePaper({ paper, abstract, summary, difficulty })
      setSaved(true)
    }
  }

  const parsed = summary ? parseSummary(summary) : null

  return (
    <div className="result-screen">
      <button className="btn btn-ghost back-btn" onClick={onBack}>← Back to results</button>

      <div className="result-meta">
        <span className="result-year">{paper.year}</span>
        <h2 className="result-title">{paper.title}</h2>
        <p className="result-authors">{paper.authors}</p>
        <p className="result-journal">{paper.journal}</p>
      </div>

      <div className="difficulty-bar">
        <span className="difficulty-label">Reading level:</span>
        {DIFFICULTIES.map(d => (
          <button
            key={d}
            className={`difficulty-btn${difficulty === d ? ' active' : ''}`}
            onClick={() => handleDifficulty(d)}
            disabled={loading}
          >
            {d.charAt(0).toUpperCase() + d.slice(1)}
          </button>
        ))}
      </div>

      {loading && <Spinner message="Fetching abstract and generating plain-English summary..." />}

      {error && !loading && (
        <div className="error-box">
          <p className="error-msg">⚠ {error}</p>
          <button className="btn btn-primary" onClick={load}>Retry</button>
        </div>
      )}

      {!loading && !error && abstract && summary && (
        <>
          <div className="panels">
            <div className="panel panel-abstract">
              <h4 className="panel-heading">Original Abstract</h4>
              <p className="abstract-text">{abstract}</p>
            </div>
            <div className="panel panel-summary">
              <h4 className="panel-heading">Plain-English Summary</h4>
              {parsed && Object.keys(parsed).length > 0 ? (
                <div className="summary-sections">
                  {SECTION_LABELS.map(label => parsed[label] ? (
                    <div key={label} className="summary-section">
                      <h5 className="summary-section-label">{label}</h5>
                      <p>{parsed[label]}</p>
                    </div>
                  ) : null)}
                </div>
              ) : (
                <p className="abstract-text">{summary}</p>
              )}
            </div>
          </div>

          <div className="result-actions">
            <button className={`btn ${saved ? 'btn-saved' : 'btn-primary'}`} onClick={handleSave}>
              {saved ? '✓ Saved' : '⊕ Save Summary'}
            </button>
          </div>
        </>
      )}
    </div>
  )
}
