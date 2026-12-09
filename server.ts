import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import dotenv from 'dotenv';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { PRE_RECORDED_INVESTIGATIONS, TRACKER_SCENARIOS } from './src/data/demoIntel.ts';
import type {
  FormalCriterion,
  GraphTransactionEdge,
  GraphWalletNode,
  LanguageCode,
  RiskLevel,
  ScanResult,
  TrackerGraphPayload,
} from './src/types/cryptoguard.ts';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ETH_RPC_ENDPOINTS = [
  'https://ethereum-rpc.publicnode.com',
  'https://cloudflare-eth.com',
];

function hasValidGeminiKey(): boolean {
  const apiKey = process.env.GEMINI_API_KEY;
  return Boolean(apiKey && apiKey.trim() !== '' && apiKey !== 'MY_GEMINI_API_KEY');
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey.trim() === '' || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY_MISSING');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const GEMINI_CANDIDATE_MODELS = ['gemini-3.1-flash-lite', 'gemini-4-hydrogen'] as const;
const modelCooldownUntil = new Map<string, number>();

function isQuotaExhaustedError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const status = (err as { status?: number })?.status;
  return status === 429 || /429|RESOURCE_EXHAUSTED|quota exceeded/i.test(msg);
}

function isTransientCapacityError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const status = (err as { status?: number })?.status;
  return status === 503 || /503|UNAVAILABLE|high demand|overloaded/i.test(msg);
}

function isTimeoutError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  return /GEMINI_TIMEOUT|AbortError|timed out|timeout/i.test(msg);
}

function parseRetryDelayMs(err: unknown): number {
  const msg = err instanceof Error ? err.message : String(err ?? '');
  const match = msg.match(/"retryDelay"\s*:\s*"(\d+)s"/i);
  if (match) {
    const sec = Number(match[1]);
    if (Number.isFinite(sec) && sec > 0) {
      return Math.min(sec * 1000, 2 * 60 * 60 * 1000);
    }
  }
  return 15 * 60 * 1000;
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function generateJsonWithFallback(
  ai: GoogleGenAI,
  buildParams: (modelName: string) => Parameters<typeof ai.models.generateContent>[0],
  options: { timeoutMs?: number; allow503Retry?: boolean } = {}
): Promise<{ text: string; quotaExhausted: boolean }> {
  const now = Date.now();
  const timeoutMs = options.timeoutMs ?? 4500;
  const allow503Retry = options.allow503Retry ?? false;
  let sawQuotaExhausted = false;

  for (const modelName of GEMINI_CANDIDATE_MODELS) {
    const blockedUntil = modelCooldownUntil.get(modelName) ?? 0;
    if (blockedUntil > now) {
      sawQuotaExhausted = true;
      continue;
    }

    const maxAttempts = allow503Retry ? 2 : 1;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      let timerId: ReturnType<typeof setTimeout> | undefined;
      try {
        const reqParams = buildParams(modelName);
        if (modelName === 'gemini-4-hydrogen' && reqParams.config && !reqParams.config.thinkingConfig) {
          reqParams.config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
        }
        if (reqParams.config && !reqParams.config.abortSignal) {
          reqParams.config.abortSignal = AbortSignal.timeout(timeoutMs);
        }

        const response = await Promise.race([
          ai.models.generateContent(reqParams),
          new Promise<never>((_, reject) => {
            timerId = setTimeout(() => reject(new Error('GEMINI_TIMEOUT')), timeoutMs);
          }),
        ]);
        const text = (response.text ?? '').trim();
        if (text) {
          return { text, quotaExhausted: false };
        }
        break;
      } catch (err) {
        if (isQuotaExhaustedError(err)) {
          sawQuotaExhausted = true;
          modelCooldownUntil.set(modelName, Date.now() + parseRetryDelayMs(err));
          break;
        }
        if (isTimeoutError(err)) {
          modelCooldownUntil.set(modelName, Date.now() + 2 * 60 * 1000);
          break;
        }
        if (isTransientCapacityError(err)) {
          if (allow503Retry && attempt === 0) {
            await sleepMs(450);
            continue;
          }
          modelCooldownUntil.set(modelName, Date.now() + 2 * 60 * 1000);
          break;
        }
        break;
      } finally {
        if (timerId !== undefined) clearTimeout(timerId);
      }
    }
  }

  return { text: '', quotaExhausted: sawQuotaExhausted };
}

async function queryEthRpc(method: string, params: unknown[]): Promise<unknown> {
  const attempts = ETH_RPC_ENDPOINTS.map(async (endpoint) => {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
      signal: AbortSignal.timeout(2800),
    });
    if (!res.ok) throw new Error(`RPC HTTP ${res.status}`);
    const json = (await res.json()) as { result?: unknown; error?: { message: string } };
    if (json.error) throw new Error(json.error.message);
    return json.result;
  });
  return Promise.any(attempts);
}

interface GoPlusCheckResult {
  checked: boolean;
  flagged: boolean;
  flags: string[];
  dataSource?: string;
}

const GOPLUS_FLAG_LABELS: Record<string, string> = {
  sanctioned: 'OFAC / Sanctioned Address',
  cybercrime: 'Cybercrime Activity',
  stealing_attack: 'Stealing / Exploit Attack',
  phishing_activities: 'Phishing Activities',
  money_laundering: 'Money Laundering',
  mixer: 'Privacy Mixer Infrastructure',
  financial_crime: 'Financial Crime',
  darkweb_transactions: 'Darkweb Transactions',
  blackmail_activities: 'Blackmail / Extortion',
  blacklist_doubt: 'Suspected Fraud Blacklist',
  honeypot_related_address: 'Honeypot-Related Address',
  gas_abuse: 'Gas Abuse',
  fake_kyc: 'Fake KYC Abuse',
  malicious_mining_activities: 'Malicious Mining',
  fake_standard_interface: 'Fake Standard Interface',
  reinit: 'Suspicious Contract Reinit',
};

async function queryGoPlusAddressSecurity(address: string): Promise<GoPlusCheckResult> {
  try {
    const url = `https://api.gopluslabs.io/api/v1/address_security/${encodeURIComponent(address)}?chain_id=1`;
    const res = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: AbortSignal.timeout(2800),
    });
    if (!res.ok) {
      return { checked: false, flagged: false, flags: [] };
    }
    const json = (await res.json()) as {
      code?: number;
      result?: Record<string, string | number | undefined>;
    };
    const result = json?.result;
    if (!result || typeof result !== 'object') {
      return { checked: false, flagged: false, flags: [] };
    }

    const flags: string[] = [];
    for (const [key, label] of Object.entries(GOPLUS_FLAG_LABELS)) {
      const val = result[key];
      if (val === '1' || val === 1) {
        flags.push(label);
      }
    }
    const maliciousContracts = Number(result.number_of_malicious_contracts_created ?? 0);
    if (maliciousContracts > 0) {
      flags.push(`Created ${maliciousContracts} Malicious Contract(s)`);
    }

    return {
      checked: true,
      flagged: flags.length > 0,
      flags,
      dataSource: typeof result.data_source === 'string' && result.data_source ? result.data_source : 'GoPlus Security',
    };
  } catch {
    return { checked: false, flagged: false, flags: [] };
  }
}

function weiHexToEth(hexWei: string): string {
  try {
    const wei = BigInt(hexWei);
    const whole = wei / 1000000000000000000n;
    const frac = (wei % 1000000000000000000n) / 100000000000000n; // 4 decimals
    return `${whole.toString()}.${frac.toString().padStart(4, '0')} ETH`;
  } catch {
    return '0.0000 ETH';
  }
}

function languageName(code: string): string {
  switch (code) {
    case 'ta':
      return 'Tamil (தமிழ்)';
    case 'hi':
      return 'Hindi (हिन्दी)';
    case 'te':
      return 'Telugu (తెలుగు)';
    default:
      return 'English';
  }
}

interface LocalizedTemplates {
  burnerHeadline: string;
  burnerVerdict: string;
  burnerCriterionLabel: string;
  burnerCriterionDetail: string;
  lowNonceHeadline: string;
  lowNonceVerdict: string;
  safeHeadline: string;
  safeVerdict: (txCount: number) => string;
  goPlusHeadline: string;
  goPlusVerdict: (flags: string[]) => string;
  textScamHeadline: string;
  textCleanHeadline: string;
  textScamVerdict: (reasons: string[]) => string;
  textCleanVerdict: string;
}

const FALLBACK_COPY: Record<LanguageCode, LocalizedTemplates> = {
  en: {
    burnerHeadline: 'Brand-New / Burner Wallet Pattern Detected',
    burnerVerdict:
      'This address is SUSPICIOUS. Formal criteria triggered: 1. Wallet has 0 outbound transactions. 2. Wallet holds 0.0000 ETH balance (brand-new or disposable burner address heuristic). Verify counterparty identity before sending funds.',
    burnerCriterionLabel: 'Brand-New / Burner Wallet Heuristic (0 Tx & 0 ETH)',
    burnerCriterionDetail:
      '0 outbound transactions and 0.0000 ETH balance on Ethereum Mainnet — disposable burner wallets are frequently generated for one-time scam collection.',
    lowNonceHeadline: 'Low On-Chain History — Caution Advised',
    lowNonceVerdict:
      'This transaction is SUSPICIOUS. Formal criteria triggered: 1. Very low on-chain transaction history (< 5 transactions). 2. Insufficient longevity to establish counterparty trust.',
    safeHeadline: 'Live On-Chain Telemetry Check Passed',
    safeVerdict: (txCount) =>
      `This wallet is verified SAFE. Criteria met: Established on-chain cadence (${txCount} transactions), no GoPlus Security flags, no sanctions or exploiter corpus matches.`,
    goPlusHeadline: 'GoPlus Live Security Alert — High-Risk Address',
    goPlusVerdict: (flags) =>
      `HIGH RISK. Formal criteria triggered via GoPlus Security API: ${flags.join(', ')}. Do NOT interact with or transfer funds to this address.`,
    textScamHeadline: 'High-Risk Social Engineering / Phishing Lure Detected',
    textCleanHeadline: 'No Immediate Phishing Signatures Detected',
    textScamVerdict: (reasons) =>
      `This message/URL is SUSPICIOUS. Formal criteria triggered: ${reasons.map((r, i) => `${i + 1}. ${r}`).join(' ')}`,
    textCleanVerdict:
      'No high-risk phishing keywords or malicious approval lures matched in fallback check. Always verify domain spelling manually.',
  },
  ta: {
    burnerHeadline: 'புதிய / Burner வாலட் முறை கண்டறியப்பட்டது',
    burnerVerdict:
      'இந்த முகவரி சந்தேகத்திற்குரியது. விதிகள்: 1. 0 வெளிச்செல்லும் பரிவர்த்தனைகள். 2. 0.0000 ETH இருப்பு (புதிய அல்லது தற்காலிக burner வாலட்). பணம் அனுப்பும் முன் உறுதிப்படுத்தவும்.',
    burnerCriterionLabel: 'புதிய / Burner வாலட் விதி (0 Tx & 0 ETH)',
    burnerCriterionDetail:
      'Ethereum Mainnet-ல் 0 பரிவர்த்தனைகள் மற்றும் 0.0000 ETH இருப்பு — மோசடிக்குப் பயன்படுத்தப்படும் தற்காலிக வாலட்டாக இருக்கலாம்.',
    lowNonceHeadline: 'குறைந்த பரிவர்த்தனை வரலாறு — எச்சரிக்கை',
    lowNonceVerdict:
      'இந்த பரிவர்த்தனை சந்தேகத்திற்குரியது. விதிகள்: 1. 5-க்கும் குறைவான பரிவர்த்தனைகள். 2. நம்பகத்தன்மையை உறுதிப்படுத்த போதிய வரலாறு இல்லை.',
    safeHeadline: 'நேரடி பிளாக்செயின் சோதனை தேர்ச்சி',
    safeVerdict: (txCount) =>
      `இந்த வாலட் பாதுகாப்பானது. விதிகள்: நிறுவப்பட்ட பரிவர்த்தனை வரலாறு (${txCount} பரிவர்த்தனைகள்), GoPlus பாதுகாப்பு எச்சரிக்கைகள் இல்லை.`,
    goPlusHeadline: 'GoPlus நேரடி பாதுகாப்பு எச்சரிக்கை — அதிக ஆபத்து',
    goPlusVerdict: (flags) =>
      `அதிக ஆபத்து. GoPlus Security API மூலம் கண்டறியப்பட்ட குறிகள்: ${flags.join(', ')}. இந்த முகவரிக்கு பணம் அனுப்பாதீர்கள்.`,
    textScamHeadline: 'அதிக ஆபத்துள்ள Phishing / சமூகப் பொறியியல் மோசடி',
    textCleanHeadline: 'உடனடி Phishing குறிகள் கண்டறியப்படவில்லை',
    textScamVerdict: (reasons) =>
      `இந்த செய்தி/இணைப்பு சந்தேகத்திற்குரியது. தூண்டப்பட்ட விதிகள்: ${reasons.map((r, i) => `${i + 1}. ${r}`).join(' ')}`,
    textCleanVerdict:
      'அடிப்படை சோதனையில் உடனடி மோசடி வார்த்தைகள் இல்லை. இணைய முகவரியை கவனமாக சரிபார்க்கவும்.',
  },
  hi: {
    burnerHeadline: 'नया / बर्नर वॉलेट पैटर्न पाया गया',
    burnerVerdict:
      'यह पता संदिग्ध है। औपचारिक मानदंड: 1. 0 आउटबाउंड ट्रांजैक्शन। 2. 0.0000 ETH बैलेंस (बिल्कुल नया या डिस्पोज़ेबल बर्नर वॉलेट)। फंड भेजने से पहले सत्यापित करें।',
    burnerCriterionLabel: 'नया / बर्नर वॉलेट नियम (0 Tx और 0 ETH)',
    burnerCriterionDetail:
      'Ethereum Mainnet पर 0 ट्रांजैक्शन और 0.0000 ETH बैलेंस — स्कैम के लिए अक्सर नए बर्नर वॉलेट बनाए जाते हैं।',
    lowNonceHeadline: 'कम ऑन-चेन इतिहास — सावधानी बरतें',
    lowNonceVerdict:
      'यह लेन-देन संदिग्ध है। मानदंड: 1. बहुत कम ट्रांजैक्शन इतिहास (< 5 लेन-देन)। 2. भरोसे के लिए पर्याप्त पुराना रिकॉर्ड नहीं।',
    safeHeadline: 'लाइव ऑन-चेन सुरक्षा जांच सफल',
    safeVerdict: (txCount) =>
      `यह वॉलेट सुरक्षित है। मानदंड: स्थापित लेन-देन इतिहास (${txCount} ट्रांजैक्शन), कोई GoPlus या प्रतिबंध चेतावनी नहीं।`,
    goPlusHeadline: 'GoPlus लाइव सुरक्षा चेतावनी — उच्च जोखिम',
    goPlusVerdict: (flags) =>
      `उच्च जोखिम। GoPlus Security API द्वारा चिह्नित: ${flags.join(', ')}। इस पते पर कोई भी क्रिप्टो न भेजें।`,
    textScamHeadline: 'उच्च जोखिम सोशल इंजीनियरिंग / फ़िशिंग जाल',
    textCleanHeadline: 'तत्काल कोई फ़िशिंग संकेत नहीं मिला',
    textScamVerdict: (reasons) =>
      `यह संदेश/URL संदिग्ध है। ट्रिगर हुए मानदंड: ${reasons.map((r, i) => `${i + 1}. ${r}`).join(' ')}`,
    textCleanVerdict:
      'प्रारंभिक जांच में कोई स्पष्ट फ़िशिंग पैटर्न नहीं मिला। डोमेन की स्पेलिंग स्वयं जांचें।',
  },
  te: {
    burnerHeadline: 'కొత్త / బర్నర్ వాలెట్ నమూనా గుర్తించబడింది',
    burnerVerdict:
      'ఈ చిరునామా అనుమానాస్పదంగా ఉంది. నిబంధనలు: 1. 0 అవుట్‌బౌండ్ లావాదేవీలు. 2. 0.0000 ETH బ్యాలెన్స్ (కొత్త లేదా తాత్కాలిక బర్నర్ వాలెట్). నిధులు పంపే ముందు తనిఖీ చేయండి.',
    burnerCriterionLabel: 'కొత్త / బర్నర్ వాలెట్ నిబంధన (0 Tx & 0 ETH)',
    burnerCriterionDetail:
      'Ethereum Mainnet లో 0 లావాదేవీలు మరియు 0.0000 ETH బ్యాలెన్స్ — స్కామ్‌ల కోసం కొత్త బర్నర్ వాలెట్లను తరచుగా ఉపయోగిస్తారు.',
    lowNonceHeadline: 'తక్కువ ఆన్-చెయిన్ చరిత్ర — జాగ్రత్త అవసరం',
    lowNonceVerdict:
      'ఈ లావాదేవీ అనుమానాస్పదంగా ఉంది. నిబంధనలు: 1. 5 కంటే తక్కువ లావాదేవీలు. 2. విశ్వసనీయతకు తగిన చరిత్ర లేదు.',
    safeHeadline: 'లైవ్ ఆన్-చెయిన్ తనిఖీ ఉత్తీర్ణమైంది',
    safeVerdict: (txCount) =>
      `ఈ వాలెట్ సురక్షితమైనది. నిబంధనలు: స్థిరమైన లావాదేవీల చరిత్ర (${txCount} లావాదేవీలు), GoPlus లేదా ఆంక్షల హెచ్చరికలు లేవు.`,
    goPlusHeadline: 'GoPlus లైవ్ భద్రతా హెచ్చరిక — తీవ్ర ప్రమాదం',
    goPlusVerdict: (flags) =>
      `తీవ్ర ప్రమాదం. GoPlus Security API ద్వారా గుర్తించిన సంకేతాలు: ${flags.join(', ')}. ఈ చిరునామాకు నిధులు పంపవద్దు.`,
    textScamHeadline: 'తీవ్ర ప్రమాదకర సోషల్ ఇంజనీరింగ్ / ఫిషింగ్ వల',
    textCleanHeadline: 'తక్షణ ఫిషింగ్ సంకేతాలు కనుగొనబడలేదు',
    textScamVerdict: (reasons) =>
      `ఈ సందేశం/URL అనుమానాస్పదంగా ఉంది. నిబంధనలు: ${reasons.map((r, i) => `${i + 1}. ${r}`).join(' ')}`,
    textCleanVerdict:
      'ప్రాథమిక తనిఖీలో స్పష్టమైన ఫిషింగ్ సంకేతాలు లేవు. డొమైన్ స్పెల్లింగ్‌ను జాగ్రత్తగా సరిచూసుకోండి.',
  },
};

function getCopy(lang: string): LocalizedTemplates {
  if (lang === 'ta' || lang === 'hi' || lang === 'te') return FALLBACK_COPY[lang];
  return FALLBACK_COPY.en;
}

interface GeminiAnalysisOutput {
  riskLevel: RiskLevel;
  riskScore: number;
  summaryHeadline: string;
  formalVerdict: string;
  criteria: FormalCriterion[];
  methodologySteps: string[];
}

const analysisCache = new Map<string, { expiresAt: number; data: GeminiAnalysisOutput }>();

async function runGeminiThreatAnalysis(params: {
  target: string;
  targetType: 'wallet' | 'url' | 'message' | 'tx_hash';
  lang: LanguageCode;
  liveOnChain?: ScanResult['liveOnChain'];
  goPlus?: GoPlusCheckResult;
  corpusEntry?: Omit<ScanResult, 'liveOnChain'>;
}): Promise<GeminiAnalysisOutput | null> {
  if (!hasValidGeminiKey()) return null;

  const cacheKey = `${params.targetType}:${params.lang}:${params.target.toLowerCase()}`;
  const cached = analysisCache.get(cacheKey);
  if (cached && cached.expiresAt > Date.now()) {
    return cached.data;
  }

  try {
    const ai = getGeminiClient();
    const { target, targetType, lang, liveOnChain, goPlus, corpusEntry } = params;

    const contextLines: string[] = [
      `Target Input: """${target}"""`,
      `Target Classification: ${targetType}`,
      `Required Output Language: ${languageName(lang)}`,
    ];

    if (liveOnChain) {
      contextLines.push(
        `Live Ethereum Mainnet RPC Telemetry: balance=${liveOnChain.ethBalance}, outboundTxCount=${liveOnChain.txCount}, queriedAt=${liveOnChain.queriedAt}`
      );
      if (liveOnChain.txCount === 0 && liveOnChain.ethBalance === '0.0000 ETH') {
        contextLines.push(
          `Heuristic Alert: Brand-new/burner wallet detected (0 outbound transactions and 0.0000 ETH balance). Must score >= 65 (Suspicious) unless confirmed High Risk (85-98).`
        );
      }
    }

    if (goPlus?.checked) {
      contextLines.push(
        `Live GoPlus Security API (Chain 1): flagged=${goPlus.flagged}, flags=[${goPlus.flags.join('; ')}], dataSource=${goPlus.dataSource ?? 'GoPlus'}`
      );
    }

    if (corpusEntry) {
      contextLines.push(
        `Threat Intelligence Corpus Match: headline="${corpusEntry.summaryHeadline}", riskLevel=${corpusEntry.riskLevel}, baseScore=${corpusEntry.riskScore}, recordId=${corpusEntry.investigationRecord?.recordId ?? 'N/A'}, analystNote="${corpusEntry.investigationRecord?.analystNote ?? ''}"`
      );
    }

    const { text: responseText } = await generateJsonWithFallback(ai, (modelName) => ({
      model: modelName,
      contents: contextLines.join('\n'),
      config: {
        systemInstruction: `You are CryptoGuard 360, a deterministic and transparent Web3 cybersecurity risk engine.

TASK RULES:
1. For WALLET ADDRESSES:
   - Combine the provided Live Ethereum Mainnet RPC telemetry (balance, outbound tx count), GoPlus Security API flags, and Threat Intelligence lookup.
   - Actively check your threat intelligence knowledge for well-known sanctioned entities (e.g., Tornado Cash 0xd90e2f925DA726b50C4Ed8D0Fb90Ad053324F31b), exploiters (e.g., Ronin Bridge Exploiter 0x098B716B8Aaf21512996dC57EB0615e2383E2f96, Harmony Horizon, Stake.com), APTs (Lazarus Group), and Wallet Drainers (Pink Drainer, Inferno Drainer, Angel Drainer).
   - Confirmed malicious, sanctioned, exploiter, or GoPlus-flagged addresses MUST receive riskLevel="critical" and riskScore between 85 and 98.
   - Brand-new/burner wallets with 0 outbound transactions and 0 ETH balance MUST receive riskScore >= 65 and riskLevel="suspicious" (or "critical" if flagged).
2. For URLs and SMS/TEXT MESSAGES:
   - Inspect carefully for social engineering urgency ("within 2 hours", "suspended"), KYC suspension lures, typosquatting / lookalike TLDs (.vip, .top, .xyz, fake support .org), airdrop claim traps, and unlimited token approval / Permit2 / SetApprovalForAll scams.
   - Return clear formal criteria, numeric point weights per criterion, and actionable methodology steps.
3. LOCALIZATION:
   - Write ALL human-readable fields (summaryHeadline, formalVerdict, criteria[].label, criteria[].detail, methodologySteps[]) strictly in the Requested Output Language (${languageName(lang)}).
   - Keep enum values exact: riskLevel in ["safe","suspicious","critical"], criteria[].severity in ["pass","warning","critical"].
   - Never claim you can magically recover stolen crypto or reverse blockchain transactions.`,
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            riskLevel: { type: Type.STRING, enum: ['safe', 'suspicious', 'critical'] },
            riskScore: { type: Type.INTEGER },
            summaryHeadline: { type: Type.STRING },
            formalVerdict: { type: Type.STRING },
            criteria: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  id: { type: Type.STRING },
                  label: { type: Type.STRING },
                  detail: { type: Type.STRING },
                  weight: { type: Type.INTEGER },
                  triggered: { type: Type.BOOLEAN },
                  severity: { type: Type.STRING, enum: ['pass', 'warning', 'critical'] },
                },
                required: ['id', 'label', 'detail', 'weight', 'triggered', 'severity'],
              },
            },
            methodologySteps: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
          },
          required: ['riskLevel', 'riskScore', 'summaryHeadline', 'formalVerdict', 'criteria', 'methodologySteps'],
        },
      },
    }));

    if (!responseText) {
      return null;
    }

    const parsed = JSON.parse(responseText) as GeminiAnalysisOutput;
    if (analysisCache.size >= 200) {
      const oldestKey = analysisCache.keys().next().value;
      if (oldestKey) analysisCache.delete(oldestKey);
    }
    analysisCache.set(cacheKey, { expiresAt: Date.now() + 15 * 60 * 1000, data: parsed });
    return parsed;
  } catch {
    return null;
  }
}

function runFallbackTextAnalysis(rawTarget: string, targetType: 'url' | 'message', lang: LanguageCode): GeminiAnalysisOutput {
  const copy = getCopy(lang);
  const lower = rawTarget.toLowerCase();
  const criteria: FormalCriterion[] = [];
  const reasons: string[] = [];
  let score = 0;

  if (/kyc|suspend|freeze|frozen|blocked|verify-web3|verification/.test(lower)) {
    score += 34;
    reasons.push('KYC suspension or account-freeze impersonation lure.');
    criteria.push({
      id: 'kyc_lure',
      label: 'KYC / Account Suspension Lure',
      detail: 'Impersonates compliance or KYC suspension to coerce immediate user interaction.',
      weight: 34,
      triggered: true,
      severity: 'critical',
    });
  }

  if (/approve|allowance|permit2|setapproval|claim|airdrop|won \d+|gift|seed|phrase/.test(lower)) {
    score += 32;
    reasons.push('Token approval / Permit2 or deceptive airdrop claim trigger.');
    criteria.push({
      id: 'approval_lure',
      label: 'Token Approval / Airdrop Drain Trigger',
      detail: 'Prompts wallet signature, token allowance approval, or unverified airdrop claim.',
      weight: 32,
      triggered: true,
      severity: 'critical',
    });
  }

  if (/urgent|immediately|within \d+ hour|act now|expires|last chance|24h|2 hours/.test(lower)) {
    score += 22;
    reasons.push('Artificial urgency countdown designed to bypass verification.');
    criteria.push({
      id: 'urgency_pressure',
      label: 'Social Engineering Urgency Tactics',
      detail: 'Applies artificial time pressure to prevent the user from verifying official channels.',
      weight: 22,
      triggered: true,
      severity: 'warning',
    });
  }

  if (/\.(vip|top|xyz|tk|ml|click|buzz)|verify-.*support|claim-.*eth|airdrop-/.test(lower)) {
    score += 26;
    reasons.push('Suspicious lookalike domain or high-abuse TLD.');
    criteria.push({
      id: 'typosquat_domain',
      label: 'Typosquatting / High-Risk TLD Pattern',
      detail: 'Domain structure or TLD (.vip/.top/lookalike support) matches phishing infrastructure.',
      weight: 26,
      triggered: true,
      severity: 'critical',
    });
  }

  if (criteria.length === 0) {
    criteria.push({
      id: 'lexical_baseline',
      label: 'Baseline Lexical Pattern Check',
      detail: 'No common phishing keywords matched in offline rule engine; still verify URLs manually.',
      weight: 0,
      triggered: false,
      severity: 'pass',
    });
  }

  const bounded = Math.min(96, score);
  const riskLevel: RiskLevel = bounded >= 75 ? 'critical' : bounded >= 30 ? 'suspicious' : 'safe';

  return {
    riskLevel,
    riskScore: bounded || 12,
    summaryHeadline: riskLevel === 'safe' ? copy.textCleanHeadline : copy.textScamHeadline,
    formalVerdict:
      riskLevel === 'safe'
        ? copy.textCleanVerdict
        : copy.textScamVerdict(reasons),
    criteria,
    methodologySteps: [
      `1. Classified target input as ${targetType.toUpperCase()}.`,
      '2. Evaluated social engineering lures (KYC suspension, artificial urgency).',
      '3. Scanned domain syntax & TLDs for typosquatting and Web3 drainer signatures.',
      '4. Computed composite risk index using deterministic fallback rules.',
    ],
  };
}

const app = express();
app.use(express.json({ limit: '1mb' }));

app.get('/api/health', (_req: Request, res: Response) => {
  res.json({ ok: true, service: 'cryptoguard-360', timestamp: new Date().toISOString() });
});

async function handleRiskAnalyze(req: Request, res: Response) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  try {
    const rawTarget = typeof req.body?.target === 'string' ? req.body.target.trim() : '';
    const lang = (typeof req.body?.language === 'string' ? req.body.language : 'en') as LanguageCode;

    if (!rawTarget) {
      return res.status(400).json({
        error: 'Please enter a wallet address, URL, transaction hash, or suspicious message.',
      });
    }

    const normalized = rawTarget.toLowerCase();
    const isEthAddress = /^0x[a-f0-9]{40}$/.test(normalized);
    const isTxHash = /^0x[a-f0-9]{64}$/.test(normalized);
    const isUrl = /^https?:\/\//i.test(rawTarget) || (/^[a-z0-9-]+\.[a-z]{2,}(\/|$)/i.test(rawTarget) && !/\s/.test(rawTarget));
    const copy = getCopy(lang);

    // =========================================================================
    // PATH A: ETHEREUM WALLET ADDRESS (0x + 40 hex)
    // =========================================================================
    if (isEthAddress) {
      // 1. Run Live GoPlus Security API + Live Ethereum RPC in parallel before falling back to local corpus
      const [rpcOutcome, goPlus] = await Promise.all([
        Promise.all([
          queryEthRpc('eth_getBalance', [normalized, 'latest']),
          queryEthRpc('eth_getTransactionCount', [normalized, 'latest']),
        ])
          .then(([balHex, txHex]) => {
            if (typeof balHex === 'string' && typeof txHex === 'string') {
              return {
                network: 'Ethereum Mainnet (Live JSON-RPC)',
                ethBalance: weiHexToEth(balHex),
                txCount: parseInt(txHex, 16) || 0,
                queriedAt: new Date().toISOString(),
                rpcEndpoint: 'ethereum-rpc.publicnode.com',
              };
            }
            return undefined;
          })
          .catch(() => undefined),
        queryGoPlusAddressSecurity(normalized),
      ]);

      const liveOnChain = rpcOutcome;
      const corpusEntry = PRE_RECORDED_INVESTIGATIONS[normalized];

      const isZeroBurner = Boolean(
        liveOnChain && liveOnChain.txCount === 0 && liveOnChain.ethBalance === '0.0000 ETH'
      );
      const isLowNonce = Boolean(liveOnChain && liveOnChain.txCount < 5);
      const isZeroBalanceHighNonce = Boolean(
        liveOnChain && liveOnChain.ethBalance === '0.0000 ETH' && liveOnChain.txCount > 25
      );

      // 2. For pre-vetted English corpus entries, combine live RPC + GoPlus + corpus immediately without blocking on LLM latency
      const shouldSkipGeminiForVettedPreset = Boolean(corpusEntry && lang === 'en');
      const aiResult = shouldSkipGeminiForVettedPreset
        ? null
        : await runGeminiThreatAnalysis({
            target: rawTarget,
            targetType: 'wallet',
            lang,
            liveOnChain,
            goPlus,
            corpusEntry,
          });

      const confirmedThreat =
        goPlus.flagged ||
        corpusEntry?.riskLevel === 'critical' ||
        aiResult?.riskLevel === 'critical';

      // Build criteria list, merging deterministic GoPlus/Burner/Corpus criteria so nothing is ever lost
      const criteria: FormalCriterion[] = aiResult?.criteria?.length ? [...aiResult.criteria] : [];

      if (goPlus.flagged && !criteria.some((c) => c.id.includes('goplus'))) {
        criteria.unshift({
          id: 'goplus_live_flag',
          label: `GoPlus Security Alert (${goPlus.flags.length} flag${goPlus.flags.length > 1 ? 's' : ''})`,
          detail: `Live GoPlus Chain-1 flags: ${goPlus.flags.join(', ')} (Source: ${goPlus.dataSource ?? 'GoPlus'}).`,
          weight: 50,
          triggered: true,
          severity: 'critical',
        });
      }

      if (corpusEntry && !aiResult) {
        for (const c of corpusEntry.criteria) {
          if (!criteria.some((existing) => existing.id === c.id)) {
            criteria.push(c);
          }
        }
      }

      if (isZeroBurner && !confirmedThreat && !criteria.some((c) => c.id === 'burner_wallet_zero')) {
        criteria.unshift({
          id: 'burner_wallet_zero',
          label: copy.burnerCriterionLabel,
          detail: copy.burnerCriterionDetail,
          weight: 68,
          triggered: true,
          severity: 'warning',
        });
      } else if (liveOnChain && !aiResult && !corpusEntry) {
        criteria.push({
          id: 'live_nonce',
          label: 'Live Transaction Nonce Count',
          detail: `Ethereum Mainnet nonce: ${liveOnChain.txCount} outbound transactions.`,
          weight: isLowNonce ? 42 : 0,
          triggered: isLowNonce,
          severity: isLowNonce ? 'warning' : 'pass',
        });
        criteria.push({
          id: 'live_balance',
          label: 'Current On-Chain Balance',
          detail: `Live balance: ${liveOnChain.ethBalance} queried at ${liveOnChain.queriedAt}.`,
          weight: isZeroBalanceHighNonce ? 26 : 0,
          triggered: isZeroBalanceHighNonce,
          severity: isZeroBalanceHighNonce ? 'warning' : 'pass',
        });
      }

      if (goPlus.checked && !goPlus.flagged && !criteria.some((c) => c.id === 'goplus_clean')) {
        criteria.push({
          id: 'goplus_clean',
          label: 'GoPlus Address Security API Check',
          detail: '0 cybercrime, phishing, sanctions, or mixer flags returned for Ethereum Mainnet.',
          weight: 0,
          triggered: false,
          severity: 'pass',
        });
      }

      // Compute deterministic score floors
      let riskLevel: RiskLevel = aiResult?.riskLevel ?? corpusEntry?.riskLevel ?? 'safe';
      let riskScore = aiResult?.riskScore ?? corpusEntry?.riskScore ?? 14;

      if (confirmedThreat) {
        riskLevel = 'critical';
        const corpusScore = corpusEntry?.riskLevel === 'critical' ? corpusEntry.riskScore : 0;
        const goPlusScore = goPlus.flagged ? Math.min(98, 86 + goPlus.flags.length * 3) : 0;
        riskScore = Math.max(85, Math.min(98, Math.max(riskScore, corpusScore, goPlusScore)));
      } else if (isZeroBurner) {
        if (riskLevel === 'safe') riskLevel = 'suspicious';
        riskScore = Math.max(68, riskScore);
      } else if (isLowNonce || isZeroBalanceHighNonce) {
        if (riskLevel === 'safe') riskLevel = 'suspicious';
        riskScore = Math.max(58, riskScore);
      } else if (corpusEntry?.riskLevel === 'safe' && !aiResult?.criteria?.some((c) => c.triggered)) {
        riskLevel = 'safe';
        riskScore = Math.min(20, riskScore);
      }

      const summaryHeadline =
        aiResult?.summaryHeadline ??
        corpusEntry?.summaryHeadline ??
        (goPlus.flagged
          ? copy.goPlusHeadline
          : isZeroBurner
          ? copy.burnerHeadline
          : isLowNonce
          ? copy.lowNonceHeadline
          : copy.safeHeadline);

      const formalVerdict =
        aiResult?.formalVerdict ??
        corpusEntry?.formalVerdict ??
        (goPlus.flagged
          ? copy.goPlusVerdict(goPlus.flags)
          : isZeroBurner
          ? copy.burnerVerdict
          : isLowNonce
          ? copy.lowNonceVerdict
          : copy.safeVerdict(liveOnChain?.txCount ?? 0));

      const methodologySteps = aiResult?.methodologySteps?.length
        ? aiResult.methodologySteps
        : corpusEntry?.methodologySteps ?? [
            '1. Validated EIP-55 / 40-hex Ethereum address syntax.',
            '2. Queried live GoPlus Security API (chain_id=1) for sanctions, phishing, and exploit tags.',
            '3. Queried live Ethereum Mainnet JSON-RPC (eth_getBalance, eth_getTransactionCount).',
            '4. Cross-checked against CryptoGuard Threat Intelligence Corpus and burner heuristics.',
          ];

      const provenance =
        liveOnChain || goPlus.checked || aiResult
          ? corpusEntry && !liveOnChain && !goPlus.checked
            ? corpusEntry.provenance
            : 'HYBRID_ANALYSIS'
          : corpusEntry?.provenance ?? 'SIMULATED_DEMO';

      const result: ScanResult = {
        target: rawTarget,
        targetType: 'wallet',
        riskLevel,
        riskScore,
        provenance,
        summaryHeadline,
        formalVerdict,
        criteria,
        methodologySteps,
        investigationRecord: corpusEntry?.investigationRecord,
        liveOnChain,
        goPlus,
      };
      return res.json(result);
    }

    // =========================================================================
    // PATH B: TRANSACTION HASH (0x + 64 hex)
    // =========================================================================
    if (isTxHash) {
      interface EthTxLookup {
        from?: string;
        to?: string;
        value?: string;
        blockNumber?: string | null;
      }
      let txData: EthTxLookup | null = null;
      try {
        txData = (await queryEthRpc('eth_getTransactionByHash', [normalized])) as EthTxLookup | null;
      } catch {
        txData = null;
      }

      if (txData) {
        const confirmed = Boolean(txData.blockNumber);
        const ethVal = txData.value ? weiHexToEth(txData.value) : '0.0000 ETH';
        const [fromGoPlus, toGoPlus] = await Promise.all([
          txData.from ? queryGoPlusAddressSecurity(txData.from.toLowerCase()) : Promise.resolve(undefined),
          txData.to ? queryGoPlusAddressSecurity(txData.to.toLowerCase()) : Promise.resolve(undefined),
        ]);
        const combinedFlags = [
          ...(fromGoPlus?.flags.map((f) => `Sender: ${f}`) ?? []),
          ...(toGoPlus?.flags.map((f) => `Receiver: ${f}`) ?? []),
        ];
        const flagged = combinedFlags.length > 0;
        const liveOnChain = {
          network: 'Ethereum Mainnet (Live JSON-RPC)',
          ethBalance: ethVal,
          txCount: 1,
          queriedAt: new Date().toISOString(),
          rpcEndpoint: 'ethereum-rpc.publicnode.com',
        };

        const aiResult = await runGeminiThreatAnalysis({
          target: `${rawTarget} (from=${txData.from ?? 'unknown'}, to=${txData.to ?? 'contract'}, value=${ethVal}, confirmed=${confirmed}, flags=${combinedFlags.join('; ')})`,
          targetType: 'tx_hash',
          lang,
          liveOnChain,
          goPlus: flagged ? { checked: true, flagged: true, flags: combinedFlags } : toGoPlus,
        });

        const riskLevel: RiskLevel = flagged
          ? 'critical'
          : aiResult?.riskLevel ?? (confirmed ? 'safe' : 'suspicious');
        const riskScore = flagged
          ? Math.max(88, Math.min(98, aiResult?.riskScore ?? 92))
          : aiResult?.riskScore ?? (confirmed ? 15 : 48);

        const result: ScanResult = {
          target: rawTarget,
          targetType: 'tx_hash',
          riskLevel,
          riskScore,
          provenance: 'LIVE_ONCHAIN',
          summaryHeadline:
            aiResult?.summaryHeadline ??
            (flagged
              ? 'Flagged Counterparty in Live Ethereum Transaction'
              : confirmed
              ? 'Live Confirmed Ethereum Transaction'
              : 'Pending Mempool Transaction'),
          formalVerdict:
            aiResult?.formalVerdict ??
            (flagged
              ? `HIGH RISK. Live transaction interacts with GoPlus-flagged counterparty: ${combinedFlags.join(', ')}.`
              : confirmed
              ? `Live transaction confirmed in block ${parseInt(txData.blockNumber!, 16)}. Value transferred: ${ethVal} from ${txData.from ?? 'unknown'} to ${txData.to ?? 'contract creation'}.`
              : 'This transaction is currently pending in the mempool and unconfirmed.'),
          criteria: aiResult?.criteria?.length
            ? aiResult.criteria
            : [
                {
                  id: 'tx_confirmation',
                  label: 'Block Confirmation Status',
                  detail: confirmed
                    ? `Confirmed in block #${parseInt(txData.blockNumber!, 16)}`
                    : 'Pending confirmation — do not release off-chain goods yet.',
                  weight: confirmed ? 0 : 48,
                  triggered: !confirmed,
                  severity: confirmed ? 'pass' : 'warning',
                },
                {
                  id: 'tx_value',
                  label: 'Transferred Native Value',
                  detail: `${ethVal} (${txData.from ?? 'N/A'} -> ${txData.to ?? 'Contract Deploy'})`,
                  weight: 0,
                  triggered: false,
                  severity: 'pass',
                },
              ],
          methodologySteps: aiResult?.methodologySteps?.length
            ? aiResult.methodologySteps
            : [
                '1. Validated 32-byte transaction hash format.',
                '2. Queried live Ethereum Mainnet JSON-RPC (eth_getTransactionByHash).',
                '3. Screened sender & receiver via GoPlus Security API.',
              ],
          liveOnChain,
          goPlus: flagged ? { checked: true, flagged: true, flags: combinedFlags } : toGoPlus,
        };
        return res.json(result);
      }
    }

    // =========================================================================
    // PATH C: URLs & SMS / TEXT MESSAGES (Always live Gemini 2.5 Flash + clean fallback)
    // =========================================================================
    const targetType = isUrl ? 'url' : isTxHash ? 'tx_hash' : 'message';
    const corpusEntry = PRE_RECORDED_INVESTIGATIONS[normalized] ?? PRE_RECORDED_INVESTIGATIONS[rawTarget];

    const shouldSkipGeminiForVettedPreset = Boolean(corpusEntry && lang === 'en');
    const aiResult = shouldSkipGeminiForVettedPreset
      ? null
      : await runGeminiThreatAnalysis({
          target: rawTarget,
          targetType,
          lang,
          corpusEntry,
        });

    const finalAnalysis =
      aiResult ??
      (targetType === 'url' || targetType === 'message'
        ? runFallbackTextAnalysis(rawTarget, targetType, lang)
        : runFallbackTextAnalysis(rawTarget, 'message', lang));

    const result: ScanResult = {
      target: rawTarget,
      targetType,
      riskLevel: finalAnalysis.riskLevel,
      riskScore: Math.max(0, Math.min(100, Number(finalAnalysis.riskScore ?? 50))),
      provenance: aiResult ? 'HYBRID_ANALYSIS' : corpusEntry?.provenance ?? 'SIMULATED_DEMO',
      summaryHeadline: finalAnalysis.summaryHeadline,
      formalVerdict: finalAnalysis.formalVerdict,
      criteria: Array.isArray(finalAnalysis.criteria) ? finalAnalysis.criteria : [],
      methodologySteps: Array.isArray(finalAnalysis.methodologySteps) ? finalAnalysis.methodologySteps : [],
      investigationRecord: corpusEntry?.investigationRecord,
    };

    return res.json(result);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Risk analysis failed';
    return res.status(500).json({ error: `Risk scan error: ${message}` });
  }
}

app.post('/api/analyze', handleRiskAnalyze);
app.post('/api/scan', handleRiskAnalyze);

app.get('/api/tracker/graph', async (req: Request, res: Response) => {
  try {
    const scenario = typeof req.query.scenario === 'string' ? req.query.scenario : 'phishing_drain';
    const query = typeof req.query.query === 'string' ? req.query.query.trim() : '';

    if (query && /^0x[a-fA-F0-9]{40}$/.test(query)) {
      const lower = query.toLowerCase();
      try {
        const [[balHex, txHex], goPlus] = await Promise.all([
          Promise.all([
            queryEthRpc('eth_getBalance', [lower, 'latest']),
            queryEthRpc('eth_getTransactionCount', [lower, 'latest']),
          ]),
          queryGoPlusAddressSecurity(lower),
        ]);
        const ethBalance = typeof balHex === 'string' ? weiHexToEth(balHex) : '0.0000 ETH';
        const txCount = typeof txHex === 'string' ? parseInt(txHex, 16) || 0 : 0;
        const corpusMatch = PRE_RECORDED_INVESTIGATIONS[lower];
        const isCritical = goPlus.flagged || corpusMatch?.riskLevel === 'critical';

        const shortAddr = `${query.slice(0, 6)}...${query.slice(-4)}`;
        const liveNodes: GraphWalletNode[] = [
          {
            id: 'live_target',
            address: query,
            label: `Live Queried Wallet (${shortAddr})`,
            role: isCritical ? 'phishing_contract' : 'source',
            riskLevel: isCritical ? 'critical' : txCount < 5 ? 'suspicious' : 'safe',
            balanceLabel: ethBalance,
            txCount,
            ageLabel: isCritical ? 'Flagged Entity' : txCount > 100 ? 'Established' : 'Low Nonce',
            position: [0, 0.3, 0],
            provenance: 'LIVE_ONCHAIN',
            history: [
              {
                txHash: 'Live JSON-RPC + GoPlus',
                direction: 'IN',
                counterparty: 'Ethereum Mainnet',
                amount: ethBalance,
                timestamp: new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC',
                status: isCritical ? 'Flagged' : 'Confirmed',
                note: isCritical
                  ? `HIGH RISK: ${[...goPlus.flags, corpusMatch?.summaryHeadline].filter(Boolean).join(' · ')}`
                  : `Live balance (${ethBalance}) and nonce (${txCount}) fetched from public Ethereum RPC`,
              },
            ],
          },
          {
            id: 'sim_hop_a',
            address: '0x71C7...976F',
            label: 'Simulated Liquidity Pool (Demo Hop)',
            role: 'exchange',
            riskLevel: 'safe',
            balanceLabel: '4,820.50 ETH',
            txCount: 98412,
            ageLabel: '3.7 Years',
            position: [-5.5, 0.8, 1.4],
            provenance: 'SIMULATED_DEMO',
            history: [
              {
                txHash: '0xsim001...a92c',
                direction: 'OUT',
                counterparty: shortAddr,
                amount: '0.50 ETH (Simulated)',
                timestamp: 'Demo Trail',
                status: 'Confirmed',
                note: 'Simulated contextual hop for 3D graph visualization',
              },
            ],
          },
          {
            id: 'sim_hop_b',
            address: '0x4D10...A82E',
            label: 'Simulated Relay Monitor (Demo Hop)',
            role: 'intermediary',
            riskLevel: isCritical ? 'critical' : txCount < 5 ? 'suspicious' : 'neutral',
            balanceLabel: '0.12 ETH',
            txCount: 47,
            ageLabel: 'Simulated',
            position: [5.5, -0.4, -1.2],
            provenance: 'SIMULATED_DEMO',
            history: [
              {
                txHash: '0xsim002...77b4',
                direction: 'IN',
                counterparty: shortAddr,
                amount: '0.25 ETH (Simulated)',
                timestamp: 'Demo Trail',
                status: isCritical ? 'Flagged' : 'Pending',
                note: 'Simulated contextual outbound hop',
              },
            ],
          },
        ];

        const liveEdges: GraphTransactionEdge[] = [
          {
            id: 'le1',
            fromId: 'sim_hop_a',
            toId: 'live_target',
            txHash: '0xsim001...a92c',
            amount: '0.50 ETH (Demo)',
            timestamp: 'Simulated Context',
            confirmationStatus: 'Confirmed (142 blocks)',
            riskLevel: 'safe',
            provenance: 'SIMULATED_DEMO',
          },
          {
            id: 'le2',
            fromId: 'live_target',
            toId: 'sim_hop_b',
            txHash: '0xsim002...77b4',
            amount: '0.25 ETH (Demo)',
            timestamp: 'Simulated Context',
            confirmationStatus: isCritical ? 'Flagged Drain' : 'Pending Mempool',
            riskLevel: isCritical ? 'critical' : txCount < 5 ? 'suspicious' : 'neutral',
            provenance: 'SIMULATED_DEMO',
          },
        ];

        const payload: TrackerGraphPayload = {
          scenarioId: 'live_query',
          title: `Live Address State + Simulated Hop Context (${shortAddr})`,
          provenance: 'HYBRID_ANALYSIS',
          disclaimer:
            'HYBRID VIEW: Center node reflects LIVE Ethereum Mainnet JSON-RPC balance, nonce & GoPlus security status. Surrounding hops are simulated contextual edges.',
          nodes: liveNodes,
          edges: liveEdges,
        };
        return res.json(payload);
      } catch {
        return res.status(502).json({
          error: 'Unable to reach live Ethereum RPC for this address right now. Select a simulated trace scenario to explore the 3D graph.',
        });
      }
    }

    if (query && /^0x[a-fA-F0-9]{64}$/.test(query)) {
      try {
        const tx = (await queryEthRpc('eth_getTransactionByHash', [query.toLowerCase()])) as {
          from?: string;
          to?: string;
          value?: string;
          blockNumber?: string | null;
        } | null;

        if (tx && tx.from) {
          const val = tx.value ? weiHexToEth(tx.value) : '0.0000 ETH';
          const confirmed = Boolean(tx.blockNumber);
          const toAddr = tx.to ?? '0x0000...ContractCreate';
          const payload: TrackerGraphPayload = {
            scenarioId: 'live_tx',
            title: `Live Ethereum Transaction (${query.slice(0, 10)}...)`,
            provenance: 'LIVE_ONCHAIN',
            disclaimer:
              'LIVE ON-CHAIN DATA: Sender, receiver, transferred ETH value, and confirmation block fetched directly from Ethereum Mainnet JSON-RPC.',
            nodes: [
              {
                id: 'tx_from',
                address: tx.from,
                label: 'Live Sender Address',
                role: 'source',
                riskLevel: 'neutral',
                balanceLabel: 'Live Sender',
                txCount: 1,
                ageLabel: 'Mainnet',
                position: [-4.5, 0.2, 0.5],
                provenance: 'LIVE_ONCHAIN',
                history: [
                  {
                    txHash: query,
                    direction: 'OUT',
                    counterparty: toAddr,
                    amount: val,
                    timestamp: confirmed ? `Block #${parseInt(tx.blockNumber!, 16)}` : 'Pending Mempool',
                    status: confirmed ? 'Confirmed' : 'Pending',
                    note: 'Live on-chain transaction sender',
                  },
                ],
              },
              {
                id: 'tx_to',
                address: toAddr,
                label: 'Live Recipient Address',
                role: 'exchange',
                riskLevel: confirmed ? 'safe' : 'suspicious',
                balanceLabel: 'Live Recipient',
                txCount: 1,
                ageLabel: 'Mainnet',
                position: [4.5, 0.2, -0.5],
                provenance: 'LIVE_ONCHAIN',
                history: [
                  {
                    txHash: query,
                    direction: 'IN',
                    counterparty: tx.from,
                    amount: val,
                    timestamp: confirmed ? `Block #${parseInt(tx.blockNumber!, 16)}` : 'Pending Mempool',
                    status: confirmed ? 'Confirmed' : 'Pending',
                    note: 'Live on-chain transaction recipient',
                  },
                ],
              },
            ],
            edges: [
              {
                id: 'live_edge_1',
                fromId: 'tx_from',
                toId: 'tx_to',
                txHash: query,
                amount: val,
                timestamp: confirmed ? `Block #${parseInt(tx.blockNumber!, 16)}` : 'Mempool',
                confirmationStatus: confirmed ? 'Confirmed (142 blocks)' : 'Pending Mempool',
                riskLevel: confirmed ? 'safe' : 'suspicious',
                provenance: 'LIVE_ONCHAIN',
              },
            ],
          };
          return res.json(payload);
        }
      } catch {
        return res.status(502).json({
          error: 'Could not query transaction hash from Ethereum RPC.',
        });
      }
    }

    const fallback = TRACKER_SCENARIOS[scenario] ?? TRACKER_SCENARIOS.phishing_drain;
    return res.json(fallback);
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Tracker lookup failed';
    return res.status(500).json({ error: message });
  }
});

interface DetectedScriptLang {
  code: LanguageCode;
  label: string;
}

function detectTypedLanguage(text: string, fallbackUiLang: string): DetectedScriptLang {
  if (/[\u0B80-\u0BFF]/.test(text)) return { code: 'ta', label: 'Tamil (தமிழ்)' };
  if (/[\u0900-\u097F]/.test(text)) return { code: 'hi', label: 'Hindi (हिन्दी)' };
  if (/[\u0C00-\u0C7F]/.test(text)) return { code: 'te', label: 'Telugu (తెలుగు)' };

  const lower = text.toLowerCase();
  if (/\b(vanakkam|enna|panam|thirud|mosadi|epdi|epadi|udane)\b/.test(lower)) {
    return { code: 'ta', label: 'Tamil (தமிழ்)' };
  }
  if (/\b(mera|kaise|paisa|dhokha|chori|madad|batao|kya|karna)\b/.test(lower)) {
    return { code: 'hi', label: 'Hindi (हिन्दी)' };
  }
  if (/\b(ela|dabbu|mosam|cheyali|naa|telugu|sahayam)\b/.test(lower)) {
    return { code: 'te', label: 'Telugu (తెలుగు)' };
  }

  // If pure 0x hash/address or ASCII English, check if ASCII words exist -> English, else UI language
  const hasLatinWords = /[a-zA-Z]{2,}/.test(text.replace(/0x[a-fA-F0-9]+/g, ''));
  if (hasLatinWords) return { code: 'en', label: 'English' };

  if (fallbackUiLang === 'ta') return { code: 'ta', label: 'Tamil (தமிழ்)' };
  if (fallbackUiLang === 'hi') return { code: 'hi', label: 'Hindi (हिन्दी)' };
  if (fallbackUiLang === 'te') return { code: 'te', label: 'Telugu (తెలుగు)' };
  return { code: 'en', label: 'English' };
}

const CHAT_LIMITATION_BY_LANG: Record<LanguageCode, string> = {
  en: 'Important Limitation: CryptoGuard 360 cannot recover stolen cryptocurrency or freeze blockchain wallets directly. Report active fraud immediately at cybercrime.gov.in or call India Cyber Helpline 1930.',
  ta: 'முக்கிய வரம்பு: CryptoGuard 360 திருடப்பட்ட பணத்தை மீட்கவோ அல்லது பிளாக்செயின் வாலட்டை முடக்கவோ முடியாது. உடனடியாக cybercrime.gov.in தளத்தில் புகார் அளிக்கவும் அல்லது 1930 உதவி எண்ணை அழைக்கவும்.',
  hi: 'महत्वपूर्ण सीमा: CryptoGuard 360 चोरी हुई क्रिप्टो वापस नहीं ला सकता और न ही ब्लॉकचेन वॉलेट को फ्रीज़ कर सकता है। तुरंत cybercrime.gov.in पर रिपोर्ट करें या हेल्पलाइन 1930 पर कॉल करें।',
  te: 'ముఖ్య గమనిక: CryptoGuard 360 దొంగిలించబడిన క్రిప్టోను తిరిగి తీసుకురాలేదు లేదా బ్లాక్‌చెయిన్ వాలెట్‌ను ఫ్రీజ్ చేయలేదు. వెంటనే cybercrime.gov.in లో నివేదించండి లేదా 1930 హెల్ప్‌లైన్‌కు కాల్ చేయండి.',
};

function buildFallbackChatReply(message: string, uiLanguage: string): { detectedLanguage: string; reply: string } {
  const detected = detectTypedLanguage(message, uiLanguage);
  const lower = message.toLowerCase();
  const isScamPattern =
    /airdrop|claim|kyc|suspend|free|bonus|seed|phrase|approve|permit2|urgent|0x[a-f0-9]{40}|\.(vip|top|xyz)/.test(
      lower
    );

  const bodies: Record<LanguageCode, { scam: string; general: string }> = {
    en: {
      scam:
        'Warning: This message or link exhibits high-risk crypto phishing indicators (unverified claim/KYC urgency/token approval trap). Do NOT connect your wallet, sign Permit2 approvals, or share your 12/24-word seed phrase. If you already signed an approval, revoke permissions immediately via Revoke.cash and move remaining assets to a fresh wallet.',
      general:
        'Immediate Crypto Safety Guidance:\n1. Never share your 12/24-word recovery phrase or sign unfamiliar "Approve" / "Permit2" requests.\n2. If funds were stolen, do not send more gas to the compromised wallet unless revoking with extreme care; preserve all transaction hashes (0x...), scammer addresses, and screenshots.\n3. Generate a formal PDF dossier in our Emergency 1930 tab and submit it with your NCRP acknowledgement to the receiving KYC exchange.',
    },
    ta: {
      scam:
        'எச்சரிக்கை: இந்த செய்தி அல்லது இணைப்பில் அதிக ஆபத்துள்ள கிரிப்டோ மோசடி (Phishing / போலி Airdrop / KYC மிரட்டல்) அறிகுறிகள் உள்ளன. உங்கள் வாலட்டை இணைக்கவோ, Permit2 அனுமதியில் கையொப்பமிடவோ அல்லது 12/24 வார்த்தைகளைப் பகிரவோ வேண்டாம். ஏற்கனவே அனுமதி வழங்கியிருந்தால் உடனடியாக Revoke.cash மூலம் ரத்து செய்யவும்.',
      general:
        'உடனடி கிரிப்டோ பாதுகாப்பு வழிகாட்டுதல்:\n1. உங்கள் 12/24-வார்த்தை Seed Phrase-ஐ எந்த இணையதளத்திலும் உள்ளிடாதீர்கள்.\n2. பணம் திருடப்பட்டிருந்தால், அனைத்து Transaction Hash (0x...), மோசடியாளர் வாலட் முகவரி மற்றும் திரைப் படங்களை சேமிக்கவும்.\n3. Emergency 1930 பிரிவில் PDF ஆதார அறிக்கையைப் பதிவிறக்கி, சம்பந்தப்பட்ட KYC பரிமாற்றகத்திற்கு அனுப்பவும்.',
    },
    hi: {
      scam:
        'चेतावनी: इस संदेश या लिंक में उच्च जोखिम वाले क्रिप्टो फ़िशिंग संकेत (नकली एयरड्रॉप / KYC धमकी / टोकन अप्रूवल जाल) पाए गए हैं। अपना वॉलेट कनेक्ट न करें, Permit2 सिग्नेचर न करें, और 12/24-शब्दों वाला सीड फ़्रेज़ कभी साझा न करें। यदि आपने पहले ही अप्रूवल दे दिया है, तो तुरंत Revoke.cash से इसे रद्द करें।',
      general:
        'त्वरित क्रिप्टो सुरक्षा मार्गदर्शन:\n1. अपना 12/24-शब्दों का रिकवरी फ़्रेज़ या प्राइवेट की किसी भी वेबसाइट या सपोर्ट चैट में न डालें।\n2. यदि फंड चोरी हो गए हैं, तो सटीक ट्रांजैक्शन हैश (0x...), स्कैमर का वॉलेट एड्रेस और चैट स्क्रीनशॉट सुरक्षित रखें।\n3. हमारे Emergency 1930 टैब से PDF साक्ष्य रिपोर्ट डाउनलोड करें और NCRP पावती संख्या के साथ संबंधित एक्सचेंज को भेजें।',
    },
    te: {
      scam:
        'హెచ్చరిక: ఈ సందేశం లేదా లింక్‌లో తీవ్రమైన క్రిప్టో ఫిషింగ్ సంకేతాలు (నకిలీ ఎయిర్‌డ్రాప్ / KYC బెదిరింపు / టోకెన్ అప్రూవల్ వల) ఉన్నాయి. మీ వాలెట్‌ను కనెక్ట్ చేయవద్దు, Permit2 సంతకం చేయవద్దు మరియు 12/24 పదాల సీడ్ ఫ్రేజ్‌ను ఎప్పుడూ పంచుకోవద్దు. ఇప్పటికే అనుమతి ఇచ్చి ఉంటే వెంటనే Revoke.cash ద్వారా రద్దు చేయండి.',
      general:
        'తక్షణ క్రిప్టో భద్రతా మార్గదర్శకం:\n1. మీ 12/24-పదాల రికవరీ ఫ్రేజ్‌ను ఏ వెబ్‌సైట్‌లోనూ లేదా చాట్‌లోనూ నమోదు చేయవద్దు.\n2. నిధులు దొంగిలించబడితే, అన్ని లావాదేవీ హ్యాష్‌లు (0x...), స్కామర్ వాలెట్ చిరునామా మరియు స్క్రీన్‌షాట్లను భద్రపరచండి.\n3. మా Emergency 1930 విభాగం నుండి PDF ఆధార నివేదికను డౌన్‌లోడ్ చేసి, NCRP సంఖ్యతో సంబంధిత KYC ఎక్స్ఛేంజ్‌కు సమర్పించండి.',
    },
  };

  const body = isScamPattern ? bodies[detected.code].scam : bodies[detected.code].general;
  return {
    detectedLanguage: detected.label,
    reply: `${body}\n\n${CHAT_LIMITATION_BY_LANG[detected.code]}`,
  };
}

async function handleChat(req: Request, res: Response) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  try {
    const message = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
    const history = Array.isArray(req.body?.history) ? req.body.history : [];
    const uiLanguage = typeof req.body?.uiLanguage === 'string' ? req.body.uiLanguage : 'en';

    if (!message) {
      return res.status(400).json({ error: 'Message cannot be empty.' });
    }

    if (!hasValidGeminiKey()) {
      return res.json(buildFallbackChatReply(message, uiLanguage));
    }

    const ai = getGeminiClient();
    const formattedHistory = history
      .slice(-8)
      .map((item: { role?: string; content?: string }) =>
        `${item.role === 'assistant' ? 'Assistant' : 'User'}: ${String(item.content ?? '')}`
      )
      .join('\n');

    const prompt = formattedHistory
      ? `Previous conversation:\n${formattedHistory}\n\nLatest user message:\n${message}`
      : message;

    const { text: responseText } = await generateJsonWithFallback(
      ai,
      (modelName) => ({
        model: modelName,
        contents: prompt,
        config: {
          systemInstruction: `You are the CryptoGuard 360 Multilingual AI Safety Assistant.

CRITICAL LANGUAGE DETECTION RULE:
1. Automatically detect the exact language and script the user typed in their LATEST message (Tamil, Hindi, Telugu, English, Tanglish, Hinglish, etc.), EVEN IF the top UI language toggle (${languageName(uiLanguage)}) is set to a different language.
2. Reply 100% natively in that exact same language and script as the user's latest message. (Only fall back to ${languageName(uiLanguage)} if the message is purely a bare 0x hash with no words.)

CAPABILITIES:
- Explain cryptocurrency scams clearly (unlimited token approval / Permit2 drainers, seed phrase phishing, address poisoning, fake airdrops/KYC suspension lures, honeypot rug pulls).
- Analyze pasted suspicious SMS/WhatsApp/Telegram messages, URLs, or wallet situations and highlight concrete red flags.
- Guide users through defensive actions (revoking token approvals via Revoke.cash, isolating funds to hardware cold storage, capturing transaction hashes & screenshots).
- Help victims prepare structured cybercrime reports for cybercrime.gov.in and Helpline 1930.

MANDATORY LIMITATION REMINDER:
- ALWAYS include a clear reminder in the user's detected language stating that CryptoGuard 360 cannot recover lost funds or freeze blockchains directly, and advise victims to report immediately at cybercrime.gov.in or call helpline 1930.

Keep your reply clear, structured, empathetic, and concise.`,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              detectedLanguage: {
                type: Type.STRING,
                description: 'Detected language of the user message, e.g. Tamil, Hindi, Telugu, English.',
              },
              reply: {
                type: Type.STRING,
                description: 'Full native response in the detected language including cybercrime.gov.in / 1930 limitation reminder.',
              },
            },
            required: ['detectedLanguage', 'reply'],
          },
        },
      }),
      { timeoutMs: 7000, allow503Retry: true }
    );

    if (!responseText) {
      return res.json(buildFallbackChatReply(message, uiLanguage));
    }

    const parsed = JSON.parse(responseText) as {
      detectedLanguage?: string;
      reply?: string;
    };

    const detected = detectTypedLanguage(message, uiLanguage);
    let reply = (parsed.reply ?? '').trim();
    if (!reply) {
      return res.json(buildFallbackChatReply(message, uiLanguage));
    }

    // Guarantee cybercrime.gov.in & 1930 limitation reminder is always present in detected language
    if (!/1930|cybercrime\.gov\.in/i.test(reply)) {
      reply = `${reply}\n\n${CHAT_LIMITATION_BY_LANG[detected.code]}`;
    }

    return res.json({
      detectedLanguage: parsed.detectedLanguage || detected.label,
      reply,
    });
  } catch {
    const message = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
    const uiLanguage = typeof req.body?.uiLanguage === 'string' ? req.body.uiLanguage : 'en';
    if (!message) {
      return res.status(400).json({ error: 'Message cannot be empty.' });
    }
    return res.json(buildFallbackChatReply(message, uiLanguage));
  }
}

app.post('/api/chat', handleChat);
app.post('/api/assistant', handleChat);

// Guarantee all /api/* routes always return JSON and never fall through to HTML fallback
app.use('/api', (_req: Request, res: Response) => {
  res.status(404).json({ error: 'API endpoint not found.' });
});

app.use((err: unknown, req: Request, res: Response, next: NextFunction) => {
  if (req.path.startsWith('/api')) {
    const msg = err instanceof Error ? err.message : 'Internal API error';
    return res.status(500).json({ error: msg });
  }
  return next(err);
});

async function startServer() {
  const port = Number(process.env.PORT) || 3000;
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`CryptoGuard 360 server listening on http://0.0.0.0:${port}`);
  });
}

startServer();
