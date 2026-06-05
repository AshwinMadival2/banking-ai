/**
 * Banking AI – Full RAG Pipeline
 * All 4 Use Cases using Ollama (local) + MongoDB Atlas
 *
 * UC1 – Credit Assist      : Policy RAG → credit note recommendations
 * UC2 – Digital Marketing  : Product RAG → customer recommendations
 * UC3 – RM Copilot         : Lead RAG → who to call + script
 * UC4 – CASA Onboarding    : Compliance RAG → KYC issue detection
 */

const { MongoClient } = require('mongodb');
const axios = require('axios');

// ── CONFIG ────────────────────────────────────────────────────
const ATLAS_URI = 'mongodb+srv://ashwin:Run4fun4walk@cluster0.44kjoos.mongodb.net/?appName=Cluster0';
const OLLAMA    = 'http://localhost:11434';
const EMBED_MODEL = 'nomic-embed-text';
const CHAT_MODEL  = 'llama3.2:1b';

// ── OLLAMA HELPERS ────────────────────────────────────────────

// Get embedding vector for any text
async function embed(text) {
  const res = await axios.post(`${OLLAMA}/api/embeddings`, {
    model: EMBED_MODEL,
    prompt: text
  });
  return res.data.embedding;
}

// Ask Llama a question with context
async function ask(systemPrompt, userQuestion) {
  const res = await axios.post(`${OLLAMA}/api/chat`, {
    model: CHAT_MODEL,
    stream: false,
    messages: [
      { role: 'system', content: systemPrompt },
      { role: 'user',   content: userQuestion }
    ]
  });
  return res.data.message.content;
}

// Cosine similarity between two vectors
function cosine(a, b) {
  const dot  = a.reduce((s, v, i) => s + v * b[i], 0);
  const magA = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
  const magB = Math.sqrt(b.reduce((s, v) => s + v * v, 0));
  return (magA && magB) ? dot / (magA * magB) : 0;
}

// Find top-K most similar docs by embedding
function topK(docs, queryVec, k = 3) {
  return docs
    .filter(d => d.embedding && d.embedding.length > 0)
    .map(d => ({ ...d, score: cosine(queryVec, d.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}

// ─────────────────────────────────────────────────────────────
// STEP 1 – EMBED ALL DATA INTO ATLAS
// ─────────────────────────────────────────────────────────────

async function embedAllData(client) {
  console.log('\n╔══════════════════════════════════════════╗');
  console.log('║   STEP 1: Embedding all data into Atlas  ║');
  console.log('╚══════════════════════════════════════════╝\n');

  // ── UC1: Embed credit policy chunks ──────────────────────
  console.log('📄 UC1: Embedding credit policy chunks...');
  const uc1db = client.db('bank_credit_uc1');
  const policies = await uc1db.collection('creditPolicyChunks').find({}).toArray();
  for (const p of policies) {
    const vec = await embed(p.text);
    await uc1db.collection('creditPolicyChunks').updateOne(
      { _id: p._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${p.chunkId} – ${p.category}`);
  }

  // Also embed credit applications
  console.log('📄 UC1: Embedding credit applications...');
  const apps = await uc1db.collection('creditApplications').find({}).toArray();
  for (const a of apps) {
    const text = `${a.borrower.name} ${a.borrower.industry} ${a.creditRequest.facilityType} ${a.creditRequest.purpose} CIBIL ${a.bureauData.CIBIL.score}`;
    const vec = await embed(text);
    await uc1db.collection('creditApplications').updateOne(
      { _id: a._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${a.applicationId} – ${a.borrower.name}`);
  }

  // ── UC2: Embed products + customers ──────────────────────
  console.log('\n🎯 UC2: Embedding products...');
  const uc2db = client.db('bank_marketing_uc2');
  const products = await uc2db.collection('productCatalog').find({}).toArray();
  for (const p of products) {
    const text = `${p.productName} ${p.category} ${JSON.stringify(p.features)} segments: ${p.targetSegments.join(', ')}`;
    const vec = await embed(text);
    await uc2db.collection('productCatalog').updateOne(
      { _id: p._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${p.productCode} – ${p.productName}`);
  }

  console.log('🎯 UC2: Embedding customers...');
  const customers = await uc2db.collection('customers').find({}).toArray();
  for (const c of customers) {
    const text = `${c.profile.name} ${c.profile.occupation} ${c.profile.city} segment ${c.banking.segment} balance ${c.banking.monthlyAvgBalance} products ${c.banking.products.join(' ')}`;
    const vec = await embed(text);
    await uc2db.collection('customers').updateOne(
      { _id: c._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${c.customerId} – ${c.profile.name}`);
  }

  // ── UC3: Embed customer leads ─────────────────────────────
  console.log('\n👔 UC3: Embedding customer leads...');
  const uc3db = client.db('bank_rm_uc3');
  const leads = await uc3db.collection('customerLeads').find({}).toArray();
  for (const l of leads) {
    const opps = Object.entries(l.crossSellOpportunities)
      .map(([k, v]) => `${k} score ${v.score} ${v.reasoning}`)
      .join(', ');
    const text = `${l.profile.name} ${l.profile.occupation} ${l.profile.city} ${l.banking.segment} balance ${l.banking.monthlyAvgBalance} ${opps}`;
    const vec = await embed(text);
    await uc3db.collection('customerLeads').updateOne(
      { _id: l._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${l.customerId} – ${l.profile.name}`);
  }

  // ── UC4: Embed CASA applications + compliance rules ───────
  console.log('\n🏦 UC4: Embedding CASA applications...');
  const uc4db = client.db('bank_casa_uc4');
  const casaApps = await uc4db.collection('casaApplications').find({}).toArray();
  for (const a of casaApps) {
    const text = `${a.applicant.name} ${a.channel} ${a.accountRequested.type} ${a.accountRequested.variant} state ${a.onboardingState} KYC docs ${a.kycDocuments.map(d => d.docType).join(' ')}`;
    const vec = await embed(text);
    await uc4db.collection('casaApplications').updateOne(
      { _id: a._id },
      { $set: { embedding: vec } }
    );
    console.log(`   ✅ Embedded: ${a.applicationId} – ${a.applicant.name}`);
  }

  // Add compliance rules for UC4
  console.log('🏦 UC4: Adding & embedding compliance rules...');
  await uc4db.collection('complianceRules').deleteMany({});
  const rules = [
    { ruleId: 'KYC-001', text: 'PAN card mandatory for all account opening. Must be verified against NSDL database within 24 hours.', category: 'KYC' },
    { ruleId: 'KYC-002', text: 'Aadhaar must be stored as hash only. Raw Aadhaar number must never be stored. Last 4 digits only for display.', category: 'PII' },
    { ruleId: 'KYC-003', text: 'Photograph must have liveness check score above 0.85. Reject if below threshold.', category: 'BIOMETRIC' },
    { ruleId: 'RBI-001', text: 'CKYC check mandatory before account activation. KYC_ID must be recorded in application.', category: 'REGULATORY' },
    { ruleId: 'RBI-002', text: 'KYC documents must be retained for 8 years post account closure per RBI guidelines.', category: 'RETENTION' },
    { ruleId: 'AML-001', text: 'Initial deposit above Rs 50000 requires source of funds declaration. Flag for AML review.', category: 'AML' },
  ];
  for (const r of rules) {
    const vec = await embed(r.text);
    await uc4db.collection('complianceRules').insertOne({ ...r, embedding: vec });
    console.log(`   ✅ Embedded: ${r.ruleId} – ${r.category}`);
  }

  console.log('\n✅ All data embedded successfully!\n');
}

// ─────────────────────────────────────────────────────────────
// UC1 RAG – Credit Policy Assistant
// ─────────────────────────────────────────────────────────────

async function uc1CreditRAG(client, question) {
  console.log('\n╔══════════════════════════════════╗');
  console.log('║   UC1 – Credit Assist RAG        ║');
  console.log('╚══════════════════════════════════╝');
  console.log(`\n❓ Question: "${question}"\n`);

  const db = client.db('bank_credit_uc1');

  // 1. Embed the question
  console.log('🔢 Embedding question...');
  const queryVec = await embed(question);

  // 2. Find relevant policy chunks
  console.log('🔍 Searching policy knowledge base...');
  const policies = await db.collection('creditPolicyChunks').find({}).toArray();
  const relevant = topK(policies, queryVec, 3);

  console.log('\n📄 Relevant policies found:');
  relevant.forEach((p, i) =>
    console.log(`   ${i + 1}. [${p.category}] ${p.policyRef} (score: ${p.score.toFixed(3)})`)
  );

  // 3. Get credit applications for context
  const applications = await db.collection('creditApplications').find({}).toArray();
  const appContext = applications.map(a =>
    `Application ${a.applicationId}: ${a.borrower.name}, ${a.creditRequest.facilityType} ₹${(a.creditRequest.amountRequested/1e7).toFixed(1)}Cr, CIBIL ${a.bureauData.CIBIL.score}, Status: ${a.status}`
  ).join('\n');

  // 4. Build context for LLM
  const policyContext = relevant.map(p => `[${p.category}] ${p.policyRef}: ${p.text}`).join('\n\n');

  const systemPrompt = `You are a senior credit analyst at an Indian bank. 
You have access to the bank's credit policy and current loan applications.
Always refer to specific policy sections. Be concise and professional.
Amounts are in Indian Rupees. CIBIL scores range from 300-900.

CREDIT POLICY:
${policyContext}

CURRENT APPLICATIONS:
${appContext}`;

  // 5. Ask Llama
  console.log('\n🤖 Asking Llama...');
  const answer = await ask(systemPrompt, question);

  console.log('\n💡 Answer:');
  console.log('─'.repeat(60));
  console.log(answer);
  console.log('─'.repeat(60));

  return { relevant, answer };
}

// ─────────────────────────────────────────────────────────────
// UC2 RAG – Product Recommendation Engine
// ─────────────────────────────────────────────────────────────

async function uc2MarketingRAG(client, customerName) {
  console.log('\n╔══════════════════════════════════════╗');
  console.log('║   UC2 – Digital Marketing RAG        ║');
  console.log('╚══════════════════════════════════════╝');
  console.log(`\n👤 Finding recommendations for: ${customerName}\n`);

  const db = client.db('bank_marketing_uc2');

  // 1. Find customer
  const customer = await db.collection('customers').findOne({
    'profile.name': new RegExp(customerName, 'i')
  });
  if (!customer) { console.log('❌ Customer not found'); return; }

  console.log(`✅ Found: ${customer.profile.name} | ${customer.banking.segment} | ${customer.profile.city}`);

  // 2. Embed customer profile as query
  const queryText = `${customer.profile.occupation} ${customer.banking.segment} balance ${customer.banking.monthlyAvgBalance} products ${customer.banking.products.join(' ')}`;
  const queryVec = await embed(queryText);

  // 3. Find matching products
  const products = await db.collection('productCatalog').find({}).toArray();
  const recommended = topK(products, queryVec, 2);

  console.log('\n🎯 Recommended products:');
  recommended.forEach((p, i) =>
    console.log(`   ${i + 1}. ${p.productName} (similarity: ${p.score.toFixed(3)})`)
  );

  // 4. Ask Llama for personalised message
  const systemPrompt = `You are a bank marketing specialist in India.
Write a short, personalised marketing message for a banking customer.
Keep it under 3 sentences. Be warm and specific to their profile.
Mention the product benefit clearly.`;

  const userQ = `Customer: ${customer.profile.name}, ${customer.profile.occupation} in ${customer.profile.city}, segment: ${customer.banking.segment}, balance: ₹${customer.banking.monthlyAvgBalance.toLocaleString('en-IN')}.
Recommend this product: ${recommended[0].productName}.
Write a personalised message in ${customer.profile.preferredLanguage === 'en' ? 'English' : 'English with a warm Indian greeting'}.`;

  console.log('\n🤖 Generating personalised message...');
  const message = await ask(systemPrompt, userQ);

  console.log('\n💌 Personalised Message:');
  console.log('─'.repeat(60));
  console.log(message);
  console.log('─'.repeat(60));

  return { customer, recommended, message };
}

// ─────────────────────────────────────────────────────────────
// UC3 RAG – RM Copilot
// ─────────────────────────────────────────────────────────────

async function uc3RMCopilotRAG(client, rmQuestion) {
  console.log('\n╔══════════════════════════════════╗');
  console.log('║   UC3 – RM Copilot RAG           ║');
  console.log('╚══════════════════════════════════╝');
  console.log(`\n❓ RM Question: "${rmQuestion}"\n`);

  const db = client.db('bank_rm_uc3');

  // 1. Embed the RM's question
  const queryVec = await embed(rmQuestion);

  // 2. Find most relevant leads
  const leads = await db.collection('customerLeads').find({}).toArray();
  const relevant = topK(leads, queryVec, 3);

  console.log('👥 Most relevant leads:');
  relevant.forEach((l, i) =>
    console.log(`   ${i + 1}. ${l.profile.name} | ${l.banking.segment} | ${l.leadStatus} (score: ${l.score.toFixed(3)})`)
  );

  // 3. Build context
  const leadsContext = relevant.map(l => {
    const opps = Object.entries(l.crossSellOpportunities)
      .sort(([,a],[,b]) => b.score - a.score)
      .slice(0, 2)
      .map(([k, v]) => `${k}(${v.score})`)
      .join(', ');
    return `${l.profile.name}: ${l.banking.segment}, ₹${(l.banking.monthlyAvgBalance/1e5).toFixed(1)}L balance, top opportunities: ${opps}, last contact: ${l.lastRMInteraction.toDateString()}`;
  }).join('\n');

  const systemPrompt = `You are an AI assistant helping a Relationship Manager (RM) at an Indian bank.
You help RMs prioritize their work, prepare calling scripts, and identify cross-sell opportunities.
Be specific, actionable and concise. Use Indian banking terminology.

RELEVANT CUSTOMER LEADS:
${leadsContext}`;

  // 4. Ask Llama
  console.log('\n🤖 Asking Llama...');
  const answer = await ask(systemPrompt, rmQuestion);

  console.log('\n💡 RM Guidance:');
  console.log('─'.repeat(60));
  console.log(answer);
  console.log('─'.repeat(60));

  return { relevant, answer };
}

// ─────────────────────────────────────────────────────────────
// UC4 RAG – CASA Compliance Checker
// ─────────────────────────────────────────────────────────────

async function uc4CASAComplianceRAG(client, applicationId) {
  console.log('\n╔══════════════════════════════════════╗');
  console.log('║   UC4 – CASA Compliance RAG          ║');
  console.log('╚══════════════════════════════════════╝');
  console.log(`\n🔍 Checking compliance for: ${applicationId}\n`);

  const db = client.db('bank_casa_uc4');

  // 1. Get application
  const app = await db.collection('casaApplications').findOne({ applicationId });
  if (!app) { console.log('❌ Application not found'); return; }

  console.log(`✅ Found: ${app.applicant.name} | ${app.channel} | ${app.onboardingState}`);

  // 2. Build application summary for embedding
  const appText = `${app.applicant.name} ${app.channel} account ${app.accountRequested.type} ${app.accountRequested.variant} initial deposit ${app.accountRequested.initialDeposit} KYC docs ${app.kycDocuments.map(d => `${d.docType} ${d.ocrStatus}`).join(' ')} state ${app.onboardingState}`;
  const queryVec = await embed(appText);

  // 3. Find relevant compliance rules
  const rules = await db.collection('complianceRules').find({}).toArray();
  const relevant = topK(rules, queryVec, 4);

  console.log('\n📋 Relevant compliance rules:');
  relevant.forEach((r, i) =>
    console.log(`   ${i + 1}. [${r.category}] ${r.ruleId} (score: ${r.score.toFixed(3)})`)
  );

  // 4. Ask Llama to check compliance
  const rulesContext = relevant.map(r => `[${r.ruleId}/${r.category}]: ${r.text}`).join('\n\n');

  const appDetails = `
Application ID: ${app.applicationId}
Applicant: ${app.applicant.name}
Channel: ${app.channel}
Account Type: ${app.accountRequested.type} – ${app.accountRequested.variant}
Initial Deposit: ₹${app.accountRequested.initialDeposit.toLocaleString('en-IN')}
KYC Documents: ${app.kycDocuments.map(d => `${d.docType}(${d.ocrStatus})`).join(', ')}
Onboarding State: ${app.onboardingState}
Aadhaar: ${app.applicant.aadhaarHash ? 'Stored as hash ✅' : 'Missing ❌'}
PAN: ${app.applicant.PAN ? 'Present' : 'Missing'}`;

  const systemPrompt = `You are a compliance officer at an Indian bank reviewing CASA account opening applications.
Check the application against RBI KYC guidelines and flag any issues.
Be specific about which rule is violated and what action is needed.
Format: list issues clearly with rule reference.

COMPLIANCE RULES:
${rulesContext}`;

  console.log('\n🤖 Running compliance check...');
  const report = await ask(systemPrompt, `Review this application for compliance issues:\n${appDetails}`);

  console.log('\n📊 Compliance Report:');
  console.log('─'.repeat(60));
  console.log(report);
  console.log('─'.repeat(60));

  return { app, relevant, report };
}

// ─────────────────────────────────────────────────────────────
// MAIN – Run all 4 RAG pipelines
// ─────────────────────────────────────────────────────────────

async function main() {
  console.log('\n🚀 Banking AI – Full RAG Pipeline');
  console.log('   Ollama (local) + MongoDB Atlas\n');

  // Test Ollama connection first
  console.log('⚙️  Testing Ollama connection...');
  try {
    await axios.get(`${OLLAMA}/api/tags`);
    console.log('✅ Ollama is running\n');
  } catch (e) {
    console.error('❌ Ollama not reachable. Make sure Ollama is running.');
    console.error('   Run: ollama serve');
    process.exit(1);
  }

  const client = new MongoClient(ATLAS_URI);

  try {
    await client.connect();
    console.log('✅ Connected to MongoDB Atlas\n');

    // ── STEP 1: Embed all data ──────────────────────────────
    await embedAllData(client);

    // ── STEP 2: Run UC1 RAG ─────────────────────────────────
    await uc1CreditRAG(client,
      'Is Vikram Mehta eligible for the term loan? What policy sections apply?'
    );

    // ── STEP 3: Run UC2 RAG ─────────────────────────────────
    await uc2MarketingRAG(client, 'Aisha Patel');
    await uc2MarketingRAG(client, 'Rajesh Nair');

    // ── STEP 4: Run UC3 RAG ─────────────────────────────────
    await uc3RMCopilotRAG(client,
      'Which HNI customers should I call today for mutual fund cross-sell?'
    );

    // ── STEP 5: Run UC4 RAG ─────────────────────────────────
    await uc4CASAComplianceRAG(client, 'CASA-2024-0055');
    await uc4CASAComplianceRAG(client, 'CASA-2024-0056');

    console.log('\n╔══════════════════════════════════════════╗');
    console.log('║   ✅ All 4 RAG pipelines complete!        ║');
    console.log('╚══════════════════════════════════════════╝\n');

  } finally {
    await client.close();
  }
}

main().catch(err => {
  console.error('\n❌ Error:', err.message);
  process.exit(1);
});
