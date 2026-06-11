const BASE = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils'

export async function searchPapers(query) {
  const searchUrl = `${BASE}/esearch.fcgi?db=pubmed&term=${encodeURIComponent(query)}&retmax=5&retmode=json`
  const searchRes = await fetch(searchUrl)
  if (!searchRes.ok) throw new Error('PubMed search failed')
  const searchData = await searchRes.json()
  const ids = searchData.esearchresult?.idlist ?? []
  if (ids.length === 0) return []

  const summaryUrl = `${BASE}/esummary.fcgi?db=pubmed&id=${ids.join(',')}&retmode=json`
  const summaryRes = await fetch(summaryUrl)
  if (!summaryRes.ok) throw new Error('PubMed summary fetch failed')
  const summaryData = await summaryRes.json()

  return ids.map(id => {
    const doc = summaryData.result?.[id]
    if (!doc) return null
    const authors = (doc.authors ?? []).slice(0, 3).map(a => a.name).join(', ')
    const year = doc.pubdate ? doc.pubdate.split(' ')[0] : 'n/d'
    return {
      id,
      title: doc.title ?? 'Untitled',
      authors: authors || 'Unknown authors',
      journal: doc.fulljournalname ?? doc.source ?? 'Unknown journal',
      year,
    }
  }).filter(Boolean)
}

export async function fetchAbstract(pmid) {
  const url = `${BASE}/efetch.fcgi?db=pubmed&id=${pmid}&rettype=abstract&retmode=text`
  const res = await fetch(url)
  if (!res.ok) throw new Error('Failed to fetch abstract')
  const text = await res.text()
  if (!text || text.trim().length === 0) return null
  return text.trim()
}
