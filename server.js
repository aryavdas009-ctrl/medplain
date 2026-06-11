import express from 'express'
import cors from 'cors'
import OpenAI from 'openai'
import dotenv from 'dotenv'
import path from 'path'
import { fileURLToPath } from 'url'

dotenv.config()

const __dirname = path.dirname(fileURLToPath(import.meta.url))

const app = express()
app.use(cors())
app.use(express.json())
app.use(express.static(path.join(__dirname, 'dist')))

const client = new OpenAI({
  baseURL: 'https://openrouter.ai/api/v1',
  apiKey: process.env.OPENROUTER_API_KEY
})

const DIFFICULTY_INSTRUCTIONS = {
  simple: 'You are a medical literacy assistant. Summarize the following abstract for a smart high school student with no medical background. Structure your response with exactly four labeled sections: Research Question, Key Findings, Main Limitation, and Why It Matters. Keep each section to 2-3 sentences. Use plain English and avoid jargon.',
  intermediate: 'You are a medical literacy assistant. Summarize the following abstract for a first-year college student with basic science knowledge. Structure your response with exactly four labeled sections: Research Question, Key Findings, Main Limitation, and Why It Matters. Keep each section to 2-3 sentences. You may use common medical terms but briefly explain any specialized terminology.',
  advanced: 'You are a medical literacy assistant. Summarize the following abstract for a pre-med or graduate student with solid biology and chemistry knowledge. Structure your response with exactly four labeled sections: Research Question, Key Findings, Main Limitation, and Why It Matters. Keep each section to 2-3 sentences. You may use technical terminology appropriate for an advanced science student.'
}

app.post('/api/summarize', async (req, res) => {
  const { abstract, difficulty = 'simple' } = req.body

  if (!abstract) {
    return res.status(400).json({ error: 'Abstract is required' })
  }

  const systemPrompt = DIFFICULTY_INSTRUCTIONS[difficulty] || DIFFICULTY_INSTRUCTIONS.simple

  try {
    const response = await client.chat.completions.create({
      model: 'google/gemma-4-31b-it:free',
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: abstract }
      ]
    })
    const text = response.choices[0].message.content
    res.json({ summary: text })
  } catch (err) {
    console.error('OpenRouter API error:', err.message)
    res.status(502).json({ error: 'Failed to get summary.' })
  }
})

app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'dist', 'index.html'))
})

const PORT = process.env.PORT || 3001
app.listen(PORT, () => console.log(`MedPlain proxy server running on port ${PORT}`))
