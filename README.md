# Kural Studio V7

Tamil speech → English / Thanglish / Tamil captions.

## Render deploy (Tamil + English)
1. https://console.groq.com → sign up → API Keys → Create. Copy the key. (Code-la podatheenga.)
2. Indha folder-la irukkara ellaa files-um GitHub repo-la replace pannunga (old index.html-a delete pannunga).
3. Render → New → **Web Service** (Static Site illa) → repo select.
   - Build Command: `npm install`
   - Start Command: `npm start`
4. Environment → `GROQ_API_KEY` = unga key → Deploy.
5. `https://<your-app>.onrender.com/healthz` open pannunga → `"key": true` varanum.

## Local test
`GROQ_API_KEY=xxx npm start` → http://localhost:3000

## Notes
- Free limits (Groq, Render) maaralam; avanga console-la check pannunga.
- Render free service idle-a irundha sleep aagum; first load slow-a irukkum.
- Model maathanum na: `GROQ_LLM` env var (comma-separated list).
