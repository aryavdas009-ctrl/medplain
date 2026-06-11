const KEY = 'medplain_saved'

export function getSaved() {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? '[]')
  } catch {
    return []
  }
}

export function savePaper(entry) {
  const saved = getSaved()
  const exists = saved.find(s => s.paper.id === entry.paper.id && s.difficulty === entry.difficulty)
  if (exists) return
  saved.unshift({ ...entry, savedAt: Date.now() })
  localStorage.setItem(KEY, JSON.stringify(saved))
}

export function removePaper(paperId, difficulty) {
  const saved = getSaved().filter(s => !(s.paper.id === paperId && s.difficulty === difficulty))
  localStorage.setItem(KEY, JSON.stringify(saved))
}

export function isSaved(paperId, difficulty) {
  return getSaved().some(s => s.paper.id === paperId && s.difficulty === difficulty)
}
