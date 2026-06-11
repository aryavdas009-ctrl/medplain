export default function PaperCard({ paper, onClick }) {
  return (
    <button className="paper-card" onClick={() => onClick(paper)} aria-label={`View summary for ${paper.title}`}>
      <div className="paper-card-year">{paper.year}</div>
      <h3 className="paper-card-title">{paper.title}</h3>
      <p className="paper-card-authors">{paper.authors}</p>
      <p className="paper-card-journal">{paper.journal}</p>
      <span className="paper-card-cta">Read plain-English summary →</span>
    </button>
  )
}
