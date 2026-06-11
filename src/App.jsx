import { useState } from 'react'
import SearchBar from './components/SearchBar.jsx'
import PaperCard from './components/PaperCard.jsx'
import ResultScreen from './components/ResultScreen.jsx'
import SavedTab from './components/SavedTab.jsx'
import Spinner from './components/Spinner.jsx'
import { searchPapers } from './utils/pubmed.js'

export default function App() {
  const [tab, setTab] = useState('search')
  const [papers, setPapers] = useState([])
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState(null)
  const [selectedPaper, setSelectedPaper] = useState(null)
  const [lastQuery, setLastQuery] = useState('')

  async function handleSearch(query) {
    setSearching(true)
    setSearchError(null)
    setPapers([])
    setSelectedPaper(null)
    setLastQuery(query)
    try {
      const results = await searchPapers(query)
      if (results.length === 0) setSearchError('No papers found for that topic. Try a different search.')
      else setPapers(results)
    } catch (err) {
      setSearchError(err.message)
    } finally {
      setSearching(false)
    }
  }

  function handleCardClick(paper) {
    setSelectedPaper(paper)
  }

  function handleBack() {
    setSelectedPaper(null)
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-inner">
          <div className="logo" onClick={() => { setTab('search'); setSelectedPaper(null) }}>
            <div className="logo-icon">⚕</div>
            <span className="logo-text">MedPlain</span>
          </div>
          <nav className="nav">
            <button
              className={`nav-btn${tab === 'search' ? ' active' : ''}`}
              onClick={() => { setTab('search'); setSelectedPaper(null) }}
            >
              Search
            </button>
            <button
              className={`nav-btn${tab === 'saved' ? ' active' : ''}`}
              onClick={() => { setTab('saved'); setSelectedPaper(null) }}
            >
              Saved
            </button>
          </nav>
        </div>
      </header>

      <main className="main">
        {tab === 'search' && (
          <>
            {!selectedPaper && (
              <div className="search-page">
                <div className="hero">
                  <div className="hero-badge">✦ Real research. Plain English.</div>
                  <h1 className="hero-title">Medical research,<br /><span>simply explained.</span></h1>
                  <p className="hero-sub">Search real published studies from PubMed and get plain-English summaries you can actually understand.</p>

                </div>
                <SearchBar onSearch={handleSearch} loading={searching} />

                {searching && <Spinner message="Searching PubMed..." />}

                {searchError && !searching && (
                  <div className="error-box">
                    <p className="error-msg">⚠ {searchError}</p>
                  </div>
                )}

                {papers.length > 0 && !searching && (
                  <div className="results-section">
                    <p className="results-count">Top {papers.length} results for "<strong>{lastQuery}</strong>"</p>
                    <div className="cards-grid">
                      {papers.map(p => (
                        <PaperCard key={p.id} paper={p} onClick={handleCardClick} />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {selectedPaper && (
              <ResultScreen paper={selectedPaper} onBack={handleBack} />
            )}
          </>
        )}

        {tab === 'saved' && <SavedTab />}
      </main>

      <footer className="app-footer">
        <div className="footer-about">
          <p className="footer-about-bio">Built by Aryav Das, a student passionate about making medical research accessible to everyone.</p>
          <div className="footer-about-contact">
            <a href="mailto:aryavdas009@gmail.com">aryavdas009@gmail.com</a>
            <span className="footer-dot">·</span>
            <a href="tel:4708541310">(470) 854-1310</a>
          </div>
        </div>
        <p className="footer-legal">MedPlain uses <a href="https://pubmed.ncbi.nlm.nih.gov/" target="_blank" rel="noreferrer">PubMed</a> data. Not a substitute for professional medical advice.</p>
      </footer>
    </div>
  )
}
