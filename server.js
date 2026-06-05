const http = require('http');
const { MongoClient } = require('mongodb');
const axios = require('axios');

const ATLAS_URI = 'mongodb+srv://ashwin:Run4fun4walk@cluster0.44kjoos.mongodb.net/?appName=Cluster0';
const OLLAMA = process.env.OLLAMA_URL || 'http://localhost:11434';
const PORT = process.env.PORT || 3000;

function cosine(a, b) {
  const dot  = a.reduce((s, v, i) => s + v * b[i], 0);
  const magA = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const magB = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return (magA && magB) ? dot / (magA * magB) : 0;
}

async function embed(text) {
  const res = await axios.post(`${OLLAMA}/api/embeddings`, {
    model: 'nomic-embed-text', prompt: text
  });
  return res.data.embedding;
}

async function ask(system, question) {
  const res = await axios.post(`${OLLAMA}/api/chat`, {
    model: 'llama3.2:1b', stream: false,
    messages: [
      { role: 'system', content: system },
      { role: 'user',   content: question }
    ]
  });
  return res.data.message.content;
}

const server = http.createServer(async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.setHeader('Content-Type', 'application/json');

  if (req.method === 'OPTIONS') { res.writeHead(200); res.end(); return; }

  // Health check
  if (req.url === '/' && req.method === 'GET') {
    res.writeHead(200);
    res.end(JSON.stringify({ status: 'ok', message: 'Banking AI API running' }));
    return;
  }

  // Ask endpoint
  if (req.url === '/ask' && req.method === 'POST') {
    let body = '';
    req.on('data', chunk => body += chunk);
    req.on('end', async () => {
      try {
        const { question, uc } = JSON.parse(body);
        const client = new MongoClient(ATLAS_URI);
        await client.connect();

        let answer = '';
        let sources = [];

        if (uc === 'uc1') {
          const db = client.db('bank_credit_uc1');
          const qVec = await embed(question);
          const policies = await db.collection('creditPolicyChunks').find({ embedding: { $exists: true } }).toArray();
          sources = policies
            .map(p => ({ ...p, score: cosine(qVec, p.embedding) }))
            .sort((a, b) => b.score - a.score).slice(0, 3);
          const apps = await db.collection('creditApplications').find({}).toArray();
          const ctx = sources.map(p => `[${p.category}] ${p.policyRef}: ${p.text}`).join('\n');
          const appCtx = apps.map(a => `${a.applicationId}: ${a.borrower.name}, CIBIL ${a.bureauData.CIBIL.score}, ${a.status}`).join('\n');
          answer = await ask(`You are a senior credit analyst. Use this policy:\n${ctx}\n\nApplications:\n${appCtx}`, question);

        } else if (uc === 'uc2') {
          const db = client.db('bank_marketing_uc2');
          const qVec = await embed(question);
          const products = await db.collection('productCatalog').find({ embedding: { $exists: true } }).toArray();
          sources = products
            .map(p => ({ ...p, score: cosine(qVec, p.embedding) }))
            .sort((a, b) => b.score - a.score).slice(0, 2);
          const ctx = sources.map(p => `${p.productName}: ${JSON.stringify(p.features)}`).join('\n');
          answer = await ask(`You are a bank marketing specialist in India. Products available:\n${ctx}`, question);

        } else if (uc === 'uc3') {
          const db = client.db('bank_rm_uc3');