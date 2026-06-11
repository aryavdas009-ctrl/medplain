import { useState } from 'react'

export default function SearchBar({ onSearch, loading }) {
  const [query, setQuery] = useState('')

  function handleSubmit(e) {
    e.preventDefault()
    const q = query.trim()
    if (q) onSearch(q)
  }

  return (
    <form className="search-form" onSubmit={handleSubmit}>
      <input
        className="search-input"
        type="text"
        placeholder="Search a medical topic (e.g. type 2 diabetes, mRNA vaccines...)"
        value={query}
        onChange={e => setQuery(e.target.value)}
        disabled={loading}
        aria-label="Medical topic search"
      />
      <button className="btn btn-primary" type="submit" disabled={loading || !query.trim()}>
        {loading ? 'Searching...' : 'Search'}
      </button>
    </form>
  )
}
