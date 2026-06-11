import { useState, useEffect } from 'react'
import { getSaved, removePaper } from '../utils/storage.js'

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

export default function SavedTab() {
  const [items, setItems] = useState([])
  const [expanded, setExpanded] = useState(null)

  useEffect(() => { setItems(getSaved()) }, [])

  function handleRemove(paperId, difficulty) {
    removePaper(paperId, difficulty)
    setItems(getSaved())
    setExpanded(null)
  }

  if (items.length === 0) {
    return (
      <div className="empty-state">
        <div className="empty-icon">📋</div>
        <h3>No saved summaries yet</h3>
        <p>Search for a topic and save summaries to review them here.</p>
      </div>
    )
  }

  return (
    <div className="saved-list">
      {items.map((item, i) => {
        const key = `${item.paper.id}-${item.difficulty}`
        const isOpen = expanded === key
        const parsed = item.summary ? parseSummary(item.summary) : null
        return (
          <div key={key} className="saved-card">
            <button className="saved-card-header" onClick={() => setExpanded(isOpen ? null : key)}>
              <div className="saved-card-meta">
                <span className="result-year">{item.paper.year}</span>
                <span className={`difficulty-badge difficulty-badge--${item.difficulty}`}>{item.difficulty}</span>
              </div>
              <h3 className="paper-card-title">{item.paper.title}</h3>
              <p className="paper-card-authors">{item.paper.authors} | {item.paper.journal}</p>
              <span className="expand-indicator">{isOpen ? '▲ Collapse' : '▼ Expand'}</span>
            </button>

            {isOpen && (
              <div className="saved-card-body">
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
                  <p className="abstract-text">{item.summary}</p>
                )}
                <button
                  className="btn btn-danger"
                  onClick={() => handleRemove(item.paper.id, item.difficulty)}
                >
                  Remove
                </button>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
