import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const app = express();
const PORT = 3000;

// Initialize server-side Gemini API client
const apiKey = process.env.GEMINI_API_KEY || "dummy_api_key";
const ai = new GoogleGenAI({
  apiKey: apiKey,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// Robust generator with automatic fallback to avoid 503 Service Unavailable / High Demand errors
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

const CODE_REQUEST_PATTERN =
  /\b(code|typescript|javascript|python|program|script|function|snippet|boilerplate|implement|write a|likh[o]?|bana[o]?|api endpoint)\b/i;

function userWantsCode(text: string): boolean {
  return CODE_REQUEST_PATTERN.test(text);
}

function buildConversationSystemInstruction(clientInstruction?: string): string {
  const base =
    clientInstruction?.trim() ||
    "You are AR-AI, a helpful assistant. ALWAYS reply in simple Hindi-English (Hinglish) using plain conversational sentences. NEVER use TypeScript, JavaScript, code blocks, JSON, or programming syntax unless the user explicitly asks for code.";

  return [
    "STRICT OUTPUT RULES (HIGHEST PRIORITY):",
    "- Reply ONLY in plain Hindi-English (Hinglish) conversation.",
    "- Do NOT output TypeScript, JavaScript, code blocks, JSON, or file snippets.",
    "- Do NOT use backticks, semicolons, import/export, or programming syntax.",
    "- Explain everything in simple everyday words.",
    "- Only write code if the user's latest message explicitly asks for code.",
    "",
    base,
  ].join("\n");
}

function sanitizeHistoryContent(content: string, role: string): string {
  if (role !== "assistant") return content;
  return content
    .replace(/```[\s\S]*?```/g, "")
    .replace(/^\s*(import|export|const|let|var|function|interface|type|class)\s.+$/gm, "")
    .trim();
}

function looksLikeCodeReply(text: string): boolean {
  if (/```/.test(text)) return true;
  const codeLineCount = text
    .split("\n")
    .filter((line) =>
      /^\s*(import|export|const|let|var|function|interface|type|class|return)\b/.test(line.trim())
    ).length;
  return codeLineCount >= 2;
}

function sanitizeAssistantReply(userMessage: string, reply: string): string {
  if (!reply?.trim()) return "Kripya apna sawal dubara poochiye, main simple Hindi-English mein jawab dunga.";
  if (userWantsCode(userMessage)) return reply;

  let clean = reply.replace(/```[\w]*\n?[\s\S]*?```/g, "").trim();

  const lines = clean.split("\n").filter((line) => {
    const trimmed = line.trim();
    if (!trimmed) return true;
    if (/^\{[\s\S]*\}$/.test(trimmed)) return false;
    if (/^(import|export|const|let|var|function|interface|type|class)\b/.test(trimmed)) return false;
    if (/:\s*(string|number|boolean|void|any|unknown)\b/.test(trimmed)) return false;
    return true;
  });

  clean = lines.join("\n").replace(/\n{3,}/g, "\n\n").trim();

  if (!clean || looksLikeCodeReply(clean)) {
    return "Maaf kijiye, main aapko code nahi balki simple Hindi-English mein samjhata hoon. Kripya apna sawal normal words mein poochiye — main aapki madad karunga.";
  }

  return clean;
}

function formatApiError(error: any): string {
  const raw = error?.message || (typeof error === 'object' ? JSON.stringify(error) : String(error));
  try {
    const parsed = JSON.parse(raw);
    if (parsed?.error?.message) return parsed.error.message;
    if (parsed?.message) return parsed.message;
  } catch {
    // not JSON — fall through
  }
  const lower = raw.toLowerCase();
  if (lower.includes('quota') || lower.includes('429') || lower.includes('resource_exhausted')) {
    return 'API quota limit reached. Please wait a minute and try again, or switch to a different model.';
  }
  if (lower.includes('503') || lower.includes('unavailable') || lower.includes('high demand')) {
    return 'The AI model is temporarily busy. Please try again in a few seconds.';
  }
  return raw.length > 200 ? 'The AI service encountered an error. Please try again.' : raw;
}

async function generateContentWithFallback(params: any): Promise<any> {
  const primaryModel = params.model || "gemini-3.1-flash-lite";
  // Sequence of standard models to try in case of 503 or overload
  const modelSequence = [
    primaryModel,
    "gemini-flash-latest",
    "gemini-3.1-flash-lite"
  ].filter((model, idx, self) => self.indexOf(model) === idx);

  let lastError: any = null;

  for (const model of modelSequence) {
    const modelParams = { ...params, model };
    const maxRetries = 2;

    for (let attempt = 1; attempt <= maxRetries; attempt++) {
      try {
        console.info(`Attempting content generation with model: ${model} (attempt ${attempt}/${maxRetries})...`);
        return await ai.models.generateContent(modelParams);
      } catch (error: any) {
        lastError = error;
        
        // Print detailed result status
        const detailedError = error.message || (typeof error === 'object' ? JSON.stringify(error) : String(error));
        console.log(`[Model Sequence Info] ${model} try ${attempt}/${maxRetries} status:`, detailedError);

        const errorStr = detailedError.toLowerCase();
        const isTemporary = 
          errorStr.includes("503") || 
          errorStr.includes("unavailable") || 
          errorStr.includes("high demand") || 
          errorStr.includes("limit") || 
          errorStr.includes("busy") ||
          errorStr.includes("overloaded") ||
          (error.status && error.status === 503) ||
          (error.code && error.code === 503) ||
          (error.error && error.error.code === 503);

        if (isTemporary) {
          if (attempt < maxRetries) {
            const delay = attempt * 1000; // Optimized retry backoff for temporary load spikes
            console.info(`Temporary API issue detected. Retrying in ${delay}ms...`);
            await sleep(delay);
          } else {
            console.log(`[Model Sequence Info] ${model} tried max attempts. Switching...`);
          }
        } else {
          // Non-temporary error (e.g. payload/schema issue), let's break try the next model just in case, or throw if we run out.
          break;
        }
      }
    }
  }

  throw lastError || new Error("All fallback models failed to generate content.");
}

app.use(express.json({ limit: '25mb' }));

// Health Check API
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", mode: process.env.NODE_ENV });
});

// Chat Completion Endpoint (Multiplexed for Gemini and OpenRouter)
app.post("/api/chat", async (req, res) => {
  try {
    const { 
      provider, 
      model, 
      messages, 
      systemInstruction, 
      temperature, 
      attachment, 
      openRouterKey 
    } = req.body;

    const opkey = openRouterKey || process.env.OPENROUTER_API_KEY;

    if (provider === 'openrouter') {
      if (!opkey) {
        return res.status(400).json({ 
          error: "OpenRouter API Key not found. Please add your key in the Settings panel." 
        });
      }

      // Format messages for OpenRouter / OpenAI format
      const formattedMessages = messages.map((m: any) => ({
        role: m.role,
        content: m.content
      }));

      // If systemInstruction is custom, prepend it
      if (systemInstruction) {
        formattedMessages.unshift({
          role: "system",
          content: systemInstruction
        });
      }

      // If an attachment is present, format based on content types
      // Supports sending image base64 if it's a vision model
      if (attachment && attachment.dataUrl) {
        const lastUserIndex = [...formattedMessages].reverse().findIndex(m => m.role === 'user');
        if (lastUserIndex !== -1) {
          const actualIndex = formattedMessages.length - 1 - lastUserIndex;
          const originalContent = formattedMessages[actualIndex].content;
          
          formattedMessages[actualIndex].content = [
            { type: "text", text: originalContent },
            {
              type: "image_url",
              image_url: {
                url: attachment.dataUrl
              }
            }
          ];
        }
      }

      try {
        const response = await fetch("https://openrouter.ai/api/v1/chat/completions", {
          method: "POST",
          headers: {
            "Authorization": `Bearer ${opkey}`,
            "Content-Type": "application/json",
            "HTTP-Referer": "https://ai.studio/build",
            "X-Title": "AR-AI Assistant"
          },
          body: JSON.stringify({
            model: model || "openai/gpt-4o-mini",
            messages: formattedMessages,
            temperature: temperature ?? 0.7
          })
        });

        const data = await response.json();
        
        if (data.error) {
          return res.status(400).json({ error: data.error.message || "OpenRouter error" });
        }

        const rawReply = data.choices?.[0]?.message?.content || "No reply from model";
        const lastUserMessage = [...messages].reverse().find((m: any) => m.role === "user")?.content || "";
        const reply = sanitizeAssistantReply(lastUserMessage, rawReply);
        return res.json({ reply });

      } catch (err: any) {
        console.error("OpenRouter request error:", err);
        return res.status(500).json({ error: "Failed to communicate with OpenRouter API: " + err.message });
      }
    } else {
      // Default: Gemini API using @google/genai SDK
      if (apiKey === "dummy_api_key") {
        return res.status(400).json({ 
          error: "Gemini API Key missing on host. Please add your GEMINI_API_KEY in the Secrets panel." 
        });
      }

      let contentsPayload: any = [];

      // Translate chat history correctly for Gemini SDK
      // Note: Only 'user' or 'model' roles are supported inside chat, system instructions are separated
      const chatMessages = messages.filter((m: any) => m.role === 'user' || m.role === 'assistant');

      for (let i = 0; i < chatMessages.length; i++) {
        const msg = chatMessages[i];
        const role = msg.role === 'assistant' ? 'model' : 'user';
        const sanitizedContent = sanitizeHistoryContent(msg.content, msg.role);
        
        const parts: any[] = [{ text: sanitizedContent }];
        
        // Include attachment only on the active/last message if attached
        if (i === chatMessages.length - 1 && attachment && attachment.dataUrl) {
          // Remove base64 dataUrl header to extract pure base64 characters
          const base64Data = attachment.dataUrl.split(",")[1] || attachment.dataUrl;
          parts.unshift({
            inlineData: {
              mimeType: attachment.type,
              data: base64Data
            }
          });
        }

        contentsPayload.push({
          role,
          parts
        });
      }

      // Target system instructions & model config
      try {
        const lastUserMessage = [...chatMessages].reverse().find((m: any) => m.role === "user")?.content || "";
        const result = await generateContentWithFallback({
          model: model || "gemini-3.1-flash-lite",
          contents: contentsPayload,
          config: {
            systemInstruction: buildConversationSystemInstruction(systemInstruction),
            temperature: temperature ?? 0.7
          }
        });

        const rawReply = result.text || "No reply generated";
        const reply = sanitizeAssistantReply(lastUserMessage, rawReply);
        return res.json({ reply });
      } catch (err: any) {
        console.error("Gemini SDK request error:", err);
        return res.status(500).json({ error: formatApiError(err) });
      }
    }
  } catch (error: any) {
    console.error("Error in `/api/chat` router:", error);
    res.status(500).json({ error: error.message || "An error occurred" });
  }
});

// Function to prepend a standard 44-byte WAV header to raw 16-bit linear PCM audio buffer
function addWavHeader(pcmBuffer: Buffer, sampleRate: number = 24000): Buffer {
  const header = Buffer.alloc(44);
  const dataLength = pcmBuffer.length;
  const fileLength = 36 + dataLength;

  header.write("RIFF", 0);
  header.writeUInt32LE(fileLength, 4);
  header.write("WAVE", 8);
  header.write("fmt ", 12);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20); // Audio format (1 = PCM)
  header.writeUInt16LE(1, 22); // Channels (1 = Mono)
  header.writeUInt32LE(sampleRate, 24); // Sample rate
  header.writeUInt32LE(sampleRate * 2, 28); // Byte rate (SampleRate * Channels * BitsPerSample / 8)
  header.writeUInt16LE(2, 32); // Block align (Channels * BitsPerSample / 8)
  header.writeUInt16LE(16, 34); // Bits per sample (16-bit)
  header.write("data", 36);
  header.writeUInt32LE(dataLength, 40);

  return Buffer.concat([header, pcmBuffer]);
}

// Real-Time TTS Endpoint (Gemini Voice generator)
app.post("/api/tts", async (req, res) => {
  try {
    const { text, voice } = req.body;
    
    if (apiKey === "dummy_api_key") {
      return res.status(400).json({ error: "Gemini API Key is missing. Connect your keys in the Secrets panel." });
    }

    const cleanText = text.trim();
    if (!cleanText) {
      return res.status(400).json({ error: "Text prompt is empty" });
    }

    let response: any = null;
    let ttsError: any = null;
    const maxTtsRetries = 3;

    for (let attempt = 1; attempt <= maxTtsRetries; attempt++) {
      try {
        response = await ai.models.generateContent({
          model: "gemini-3.1-flash-tts-preview",
          contents: [{ parts: [{ text: `Say clearly and eloquently: ${cleanText}` }] }],
          config: {
            responseModalities: ["AUDIO"],
            speechConfig: {
              voiceConfig: {
                prebuiltVoiceConfig: { voiceName: voice || "Kore" },
              },
            },
          },
        });
        break; // Succeeded!
      } catch (error: any) {
        ttsError = error;
        const errMsg = error.message || (typeof error === 'object' ? JSON.stringify(error) : String(error));
        console.log(`[TTS Info] attempt ${attempt}/${maxTtsRetries} detail:`, errMsg);

        const errorStr = errMsg.toLowerCase();
        
        // Quota check: if we hit a 429 / resource exhaustion / plan limit / quota limit, abort early and request client fallback
        const isQuotaErr = 
          errorStr.includes("429") || 
          errorStr.includes("quota") || 
          errorStr.includes("resource_exhausted") || 
          errorStr.includes("exceeded") ||
          (error.status && error.status === 429) ||
          (error.code && error.code === 429) ||
          (error.error && error.error.code === 429);

        if (isQuotaErr) {
          console.log(`[TTS Info] Quota detected. Bypassing further retries.`);
          return res.json({ fallback: true, reason: "Quota exceeded", error: errMsg });
        }

        const isTemporary = 
          errorStr.includes("503") || 
          errorStr.includes("unavailable") || 
          errorStr.includes("high demand") || 
          errorStr.includes("limit") || 
          errorStr.includes("busy") ||
          errorStr.includes("overloaded") ||
          (error.status && error.status === 503) ||
          (error.code && error.code === 503) ||
          (error.error && error.error.code === 503);

        if (isTemporary && attempt < maxTtsRetries) {
          const delay = attempt * 1200;
          console.info(`Temporary TTS issue. Retrying in ${delay}ms...`);
          await sleep(delay);
        } else {
          throw error;
        }
      }
    }

    const inlineData = response?.candidates?.[0]?.content?.parts?.[0]?.inlineData;
    const base64Audio = inlineData?.data;
    
    if (base64Audio) {
      // gemini-3.1-flash-tts-preview returns raw 16-bit linear PCM audio.
      // We prepend a standard 44-byte WAV header so browsers can natively play it with HTML5 Audio.
      const pcmBuffer = Buffer.from(base64Audio, "base64");
      const wavBuffer = addWavHeader(pcmBuffer, 24000);
      const wavBase64 = wavBuffer.toString("base64");

      return res.json({ audio: wavBase64, mimeType: "audio/wav" });
    } else {
      return res.json({ fallback: true, reason: "No audio bytes returned" });
    }
  } catch (err: any) {
    const errMsg = err.message || (typeof err === 'object' ? JSON.stringify(err) : String(err));
    const isQuotaErr = errMsg.toLowerCase().includes("quota") || errMsg.toLowerCase().includes("429") || errMsg.toLowerCase().includes("resource_exhausted");
    
    if (isQuotaErr) {
      console.log("[TTS Info] Active quota limit. Requesting graceful client fallback.");
      return res.json({ fallback: true, reason: "Quota limit reached", error: errMsg });
    }
    
    console.log("[TTS Info] Recoverable TTS synthesis problem:", errMsg);
    return res.json({ fallback: true, reason: "Recoverable issue", error: errMsg });
  }
});

// Live translation endpoint (assists the Live translation agent)
app.post("/api/translate", async (req, res) => {
  try {
    const { text, source, target } = req.body;
    
    if (apiKey === "dummy_api_key") {
      return res.status(400).json({ error: "Gemini API Key is missing" });
    }

    const response = await generateContentWithFallback({
      model: "gemini-3.5-flash",
      contents: `Translate the following text from ${source || 'Auto-detect'} to ${target || 'English'}:\n\n"${text}"\n\nOnly output the translated text. Do not add explanations or wrapper text.`,
    });

    return res.json({ translation: response.text ?? "" });
  } catch (err: any) {
    console.error("Translation agent error:", err);
    res.status(500).json({ error: formatApiError(err) || "Translation failed" });
  }
});

app.post("/api/websearch", async (req, res) => {
  try {
    const { query } = req.body;

    if (apiKey === "dummy_api_key") {
      return res.status(400).json({ error: "Gemini API Key is missing" });
    }

    // Google search grounding via Gemini 3.5 Flash
    const response = await generateContentWithFallback({
      model: "gemini-3.5-flash",
      contents: query,
      config: {
        tools: [{ googleSearch: {} }]
      }
    });

    // Extract search metadata if available
    const searchChips = response.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
    const searchUrls = searchChips
      .map((chip: any) => ({
        title: chip.web?.title || "Search Source",
        url: chip.web?.uri || ""
      }))
      .filter((pair: any) => pair.url);

    return res.json({
      answer: response.text ?? "No results found.",
      metadata: searchUrls
    });

  } catch (err: any) {
    console.error("Grounded Web Search failed:", err);
    res.status(500).json({ error: formatApiError(err) || "Failed to execute grounded search" });
  }
});

// Generic proxy endpoint that forwards a request to an external API using a server-side API key.
// Requires `PROXY_API_KEY` and `PROXY_SECRET` to be set in the server `.env` for safety.
app.post('/api/proxy', async (req, res) => {
  try {
    const incomingSecret = req.headers['x-proxy-secret'] || req.body?.proxySecret;
    if (!process.env.PROXY_SECRET || String(incomingSecret) !== String(process.env.PROXY_SECRET)) {
      return res.status(403).json({ error: 'Forbidden: invalid proxy secret' });
    }

    const { url, method = 'POST', headers = {}, body } = req.body || {};
    if (!url) return res.status(400).json({ error: 'Missing target url in request body' });

    const response = await fetch(url, {
      method,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': process.env.PROXY_API_KEY ? `Bearer ${process.env.PROXY_API_KEY}` : '',
        ...headers,
      },
      body: method === 'GET' || method === 'HEAD' ? undefined : JSON.stringify(body),
    });

    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      const data = await response.json();
      return res.status(response.status).json(data);
    }

    // Fallback: return plain text or binary as needed
    const text = await response.text();
    res.status(response.status).send(text);
  } catch (err: any) {
    console.error('Proxy endpoint error:', err);
    res.status(500).json({ error: err.message || 'Proxy error' });
  }
});

// Vite Middleware for Server Configuration
async function initializeServer() {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server is running at http://localhost:${PORT}`);
  });
}

initializeServer();
