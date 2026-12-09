import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

const GEMINI_MODEL = "gemini-3.6-flash";
const PORT = 3000;

async function startServer() {
  const app = express();

  // Allow Base64 document uploads
  app.use(express.json({ limit: "10mb" }));

  // ----------------------------------------------------
  // Gemini Client
  // ----------------------------------------------------
  const getGeminiClient = () => {
    const apiKey = process.env.GEMINI_API_KEY;

    if (!apiKey) {
      throw new Error(
        "GEMINI_API_KEY environment variable is not defined."
      );
    }

    return new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          "User-Agent": "FormEase-AI",
        },
      },
    });
  };

  // ====================================================
  // 1. AI ASSISTANT CHAT
  // ====================================================
  app.post("/api/gemini/chat", async (req, res) => {
    try {
      const { messages, context } = req.body || {};

      if (!Array.isArray(messages) || messages.length === 0) {
        return res.status(400).json({
          error: "No chat messages were provided.",
        });
      }

      const ai = getGeminiClient();

      const systemInstruction = `
You are FormEase AI, an intelligent, helpful, and empathetic assistant.

Your mission is to guide users in filling out complex official forms.

Help users:
- understand form fields
- understand government/application requirements
- identify required documents
- explain difficult terminology
- provide general guidance
- translate or simplify form instructions

Keep explanations clear, concise, reassuring, and easy to understand.

Do not invent personal information or official requirements.

Active Form/Field Context:
${context || "General inquiry"}
`;

      const contents = messages.map((m: any) => ({
        role: m.role === "user" ? "user" : "model",
        parts: [
          {
            text: String(m.text || ""),
          },
        ],
      }));

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents,
        config: {
          systemInstruction,
        },
      });

      return res.json({
        text: response.text || "I could not generate a response.",
      });
    } catch (error: any) {
      console.error("Gemini Chat Error:", error);

      return res.status(500).json({
        error: "Gemini chat failed.",
        message: error?.message || "Failed to process chat.",
      });
    }
  });

  // ====================================================
  // 2. GEMINI OCR
  // ====================================================
  app.post("/api/gemini/ocr", async (req, res) => {
    const { image, docType = "Aadhaar" } = req.body || {};

    try {
      if (!image || typeof image !== "string") {
        return res.status(400).json({
          error: "No document image was provided.",
        });
      }

      const ai = getGeminiClient();

      const parts: any[] = [];

      // ----------------------------------------------
      // Convert data URL into Gemini inlineData
      // ----------------------------------------------
      if (image.startsWith("data:")) {
        const matches = image.match(
          /^data:([^;]+);base64,(.+)$/
        );

        if (!matches) {
          return res.status(400).json({
            error: "Invalid document data format.",
          });
        }

        const mimeType = matches[1];
        const base64Data = matches[2];

        parts.push({
          inlineData: {
            mimeType,
            data: base64Data,
          },
        });
      } else {
        return res.status(400).json({
          error: "Uploaded document is not in a valid Base64 format.",
        });
      }

      // ----------------------------------------------
      // OCR Prompt
      // ----------------------------------------------
      const promptText = `
This is an uploaded ${docType} document.

Read the uploaded document carefully and extract ONLY information
that is actually visible in the document.

Extract these fields:

- name: Full legal name
- dob: Date of Birth in YYYY-MM-DD format if possible
- gender: Male, Female, or Other
- address: Full postal address
- phone: Phone number if visible, otherwise empty string
- email: Email address if visible, otherwise empty string
- idNumber: The document's unique identification number

Important rules:

1. Do NOT invent information.
2. Do NOT use sample/demo information.
3. Do NOT assume the person's name.
4. Do NOT return information from previous documents.
5. If a field cannot be read, return an empty string.
6. If the document is unclear or invalid, return empty fields and a low confidence score.
7. Extract the information from THIS uploaded document only.
8. Preserve the document's actual spelling and numbers.
9. Carefully distinguish similar characters such as 0/O, 1/I, 5/S, and 8/B.
10. For Aadhaar, carefully read the 12-digit Aadhaar number if visible.

Return a confidence score from 0 to 100 based only on how clearly the document could be read.
`;

      parts.push({
        text: promptText,
      });

      // ----------------------------------------------
      // Gemini OCR request
      // ----------------------------------------------
      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: {
          parts,
        },
        config: {
          responseMimeType: "application/json",

          responseSchema: {
            type: Type.OBJECT,

            properties: {
              name: {
                type: Type.STRING,
              },

              dob: {
                type: Type.STRING,
              },

              gender: {
                type: Type.STRING,
              },

              address: {
                type: Type.STRING,
              },

              phone: {
                type: Type.STRING,
              },

              email: {
                type: Type.STRING,
              },

              idNumber: {
                type: Type.STRING,
              },

              confidence: {
                type: Type.NUMBER,
              },
            },

            required: [
              "name",
              "dob",
              "gender",
              "address",
              "phone",
              "email",
              "idNumber",
              "confidence",
            ],
          },
        },
      });

      const rawText = response.text || "{}";

      console.log("Gemini OCR Response:", rawText);

      let extracted;

      try {
        extracted = JSON.parse(rawText);
      } catch {
        return res.status(500).json({
          error: "OCR returned an invalid JSON response.",
        });
      }

      return res.json(extracted);
    } catch (error: any) {
      console.error("Gemini OCR Error:", error);

      // IMPORTANT:
      // Do NOT return fake Aarav Sharma data.
      return res.status(500).json({
        error: "OCR extraction failed.",
        message:
          error?.message ||
          "Unable to read the uploaded document.",
      });
    }
  });

  // ====================================================
  // 3. SMART FORM VALIDATION
  // ====================================================
  app.post("/api/gemini/validate", async (req, res) => {
    try {
      const { formData, formTitle } = req.body || {};

      const ai = getGeminiClient();

      const validationPrompt =
        "Evaluate this form data filled for \"" +
        String(formTitle || "Application Form") +
        "\".\n\n" +

        "Check fields for obvious errors, typos, logical inconsistencies, " +
        "format errors, missing information, and age eligibility issues.\n\n" +

        "Each issue must have:\n" +
        "- type: critical, warning, or suggestion\n" +
        "- field: name of the field\n" +
        "- message: detailed user-friendly explanation\n\n" +

        "Calculate a successScore from 0 to 100 based on completeness " +
        "and accuracy.\n\n" +

        "Form data:\n" +
        JSON.stringify(formData || {}, null, 2);

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,

        contents: validationPrompt,

        config: {
          responseMimeType: "application/json",

          responseSchema: {
            type: Type.OBJECT,

            properties: {
              issues: {
                type: Type.ARRAY,

                items: {
                  type: Type.OBJECT,

                  properties: {
                    type: {
                      type: Type.STRING,
                    },

                    field: {
                      type: Type.STRING,
                    },

                    message: {
                      type: Type.STRING,
                    },
                  },

                  required: [
                    "type",
                    "field",
                    "message",
                  ],
                },
              },

              successScore: {
                type: Type.INTEGER,
              },
            },

            required: [
              "issues",
              "successScore",
            ],
          },
        },
      });

      const rawText = response.text || "{}";

      console.log(
        "Gemini Validation Response:",
        rawText
      );

      const result = JSON.parse(rawText);

      return res.json(result);
    } catch (error: any) {
      console.error(
        "Gemini Validation Error:",
        error
      );

      return res.status(500).json({
        error: "Form validation failed.",
        message:
          error?.message ||
          "Unable to validate the form.",
      });
    }
  });

  // ====================================================
  // VITE DEVELOPMENT SERVER
  // ====================================================
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
      },

      appType: "spa",
    });

    app.use(vite.middlewares);
  } else {
    // ==================================================
    // PRODUCTION STATIC FILES
    // ==================================================
    const distPath = path.join(
      process.cwd(),
      "dist"
    );

    app.use(express.static(distPath));

    app.get(/.*/, (req, res) => {
      res.sendFile(
        path.join(distPath, "index.html")
      );
    });
  }

  // ====================================================
  // START SERVER
  // ====================================================
  app.listen(
    PORT,
    "0.0.0.0",
    () => {
      console.log(
        `Server running on http://0.0.0.0:${PORT}`
      );
    }
  );
}

startServer();