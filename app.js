let encoderSession;
let decoderSession;
let lastUpdate = Date.now();
let modelLoadTime = 0;
let tokenizer = null;

// Tokenizer vocabulary (loaded from tokenizer.json)
let vocab = {};
let reverseVocab = {};

async function loadTokenizer() {
  try {
    const response = await fetch('./model/tokenizer.json');
    const tokenizerData = await response.json();
    
    // Build vocabulary from tokenizer data
    if (tokenizerData.model && tokenizerData.model.vocab) {
      vocab = tokenizerData.model.vocab;
      reverseVocab = Object.fromEntries(
        Object.entries(vocab).map(([k, v]) => [v, k])
      );
    }
    console.log("Tokenizer loaded successfully");
  } catch (error) {
    console.error("Failed to load tokenizer:", error);
  }
}

async function loadModel() {
  const start = performance.now();
  
  // Load tokenizer first
  await loadTokenizer();
  
  // T5 model is exported as separate encoder and decoder files
  const encoderPath = "./model/encoder_model.onnx";
  const decoderPath = "./model/decoder_model.onnx";
  
  try {
    // Load both encoder and decoder models
    [encoderSession, decoderSession] = await Promise.all([
      ort.InferenceSession.create(encoderPath),
      ort.InferenceSession.create(decoderPath)
    ]);
    console.log("T5 models loaded successfully");
  } catch (error) {
    console.error("Failed to load model:", error);
    updateMetrics("Model load failed");
    return;
  }
  
  const end = performance.now();
  modelLoadTime = (end - start).toFixed(2);
  updateMetrics("Model loaded");
}

// Simple word-piece tokenization
function tokenize(text) {
  if (!vocab || Object.keys(vocab).length === 0) {
    return text.split('').map(c => vocab[c] || vocab['<unk>'] || 0);
  }
  
  // Simple character-based tokenization for T5
  const tokens = [];
  for (const char of text) {
    if (vocab[char] !== undefined) {
      tokens.push(vocab[char]);
    } else if (vocab['<unk>'] !== undefined) {
      tokens.push(vocab['<unk>']);
    }
  }
  
  // Add special tokens: <pad>=0, </s>=1, <s>=0, <unk>=2
  return [0, ...tokens, 1]; // Add <s> and </s> tokens
}

// Decode token IDs to text
function decodeTokens(tokenIds) {
  if (!reverseVocab || Object.keys(reverseVocab).length === 0) {
    return tokenIds.join('');
  }
  
  let text = '';
  for (const id of tokenIds) {
    const token = reverseVocab[id];
    if (token === '</s>' || token === '<pad>') break;
    if (token && token !== '<s>' && token !== '<unk>') {
      // Handle special tokens like "▁" (word boundary)
      if (token.startsWith('▁')) {
        text += ' ' + token.slice(1);
      } else {
        text += token;
      }
    }
  }
  return text.trim();
}

async function runInference(inputText) {
  if (!encoderSession || !decoderSession) return null;
  
  try {
    // Tokenize input
    const inputIds = tokenize(inputText);
    const inputTensor = new ort.Tensor('int64', [inputIds], [1, inputIds.length]);
    
    // Run encoder
    const encoderOutputs = await encoderSession.run({ input_ids: inputTensor });
    const hiddenStates = encoderOutputs.logits || Object.values(encoderOutputs)[0];
    
    // Prepare decoder input (start with pad token)
    let decoderInputIds = [0, 0]; // <s> = 0, <pad> = 0
    const maxLength = 50;
    const generatedIds = [];
    
    // Autoregressive generation
    for (let i = 0; i < maxLength; i++) {
      const decoderInput = new ort.Tensor('int64', [decoderInputIds], [1, decoderInputIds.length]);
      
      const outputs = await decoderSession.run({
        input_ids: decoderInput,
        encoder_hidden_states: hiddenStates
      });
      
      // Get the last token logits
      const logits = outputs.logits || Object.values(outputs)[0];
      const lastToken logits = logits.data.slice(-logits.dims[logits.dims.length - 1]);
      
      // Get the token with highest probability
      const nextTokenId = lastToken.indexOf(Math.max(...lastToken));
      generatedIds.push(nextTokenId);
      
      // Check for end token
      if (nextTokenId === 1) break; // </s> = 1
      
      // Add to decoder input for next iteration
      decoderInputIds = [...decoderInputIds, nextTokenId];
    }
    
    // Decode the generated tokens
    const outputText = decodeTokens(generatedIds);
    return outputText;
    
  } catch (error) {
    console.error("Inference error:", error);
    return null;
  }
}

function speak(text) {
  const utterance = new SpeechSynthesisUtterance(text);
  speechSynthesis.speak(utterance);
}

async function summarize(text) {
  if (!encoderSession || !decoderSession) return;

  const start = performance.now();
  
  // Run actual model inference
  const generatedText = await runInference(text);
  const end = performance.now();

  const latency = (end - start).toFixed(2);

  // Display the actual model output, or fallback only if inference failed
  if (generatedText && generatedText.length > 0) {
    document.getElementById("summary").innerText = generatedText;
    updateMetrics(`Inference: ${latency} ms`);
  } else {
    // Fallback only when inference truly fails
    const summary = "Summary: " + text.slice(0, 80) + "...";
    document.getElementById("summary").innerText = summary;
    updateMetrics(`Fallback: ${latency} ms`);
  }
}

function updateMetrics(extra) {
  document.getElementById("metrics").innerText = `
Load Time: ${modelLoadTime} ms
${extra}
`;
}

document.getElementById("conversation").addEventListener("input", () => {
  lastUpdate = Date.now();
});

document.getElementById("start").addEventListener("click", () => {
  setInterval(() => {
    const text = conversation.value;
    if (text && text.length > 0) {
      summarize(text);
    }
  }, 3000);
});

loadModel();
