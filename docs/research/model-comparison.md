@'
# LLM Model Landscape Research

**Research date:** December 16, 2026
**Project:** Hamilton City Assistant
**Purpose:** Initial research, not a final model selection.

## 1. Provider and model-family overview

| Developer | Model family | Access | Investigation focus |
|---|---|---|---|
| OpenAI | GPT | Hosted API; open-weight releases also available | SDK, structured output, tool calling |
| Anthropic | Claude | Hosted API | Reasoning, instruction following, tool workflows |
| Google | Gemini | Hosted API | Context, multimodal features, speed |
| Meta | Llama | Open-weight | Self-hosting, hardware, licence |
| Alibaba | Qwen | Hosted and open-weight options | Smaller models, structured tasks |
| Google | Gemma | Open-weight | Smaller models, local deployment |
| DeepSeek | DeepSeek | Hosted and open-weight options | Reasoning and deployment requirements |
| Mistral AI | Mistral | Hosted and open-weight options | Deployment flexibility and performance |

## 2. Initial shortlist

| Candidate | Category | Why investigate it? | Status |
|---|---|---|---|
| OpenAI GPT | Hosted | Learn model APIs using the official SDK | Initial learning provider |
| Anthropic Claude | Hosted | Compare another major provider | Research |
| Google Gemini | Hosted | Compare another major provider | Research |
| Qwen or Gemma | Open-weight | Explore local or self-hosted deployment | Research |

## 3. Evaluation criteria

When we reach practical model testing, compare:

- Answer correctness
- Instruction following
- Tool-calling reliability
- Structured-output reliability
- p95 latency
- Input and output token costs
- Context window
- Deployment requirements
- Licence and usage restrictions

## 4. Project-specific test scenarios

Later, create a set of 20 manually verified questions based only on official City of Hamilton content.

Example questions:

1. Where can a resident find information about building permits?
2. What information does the City publish about waste collection?
3. How can someone contact the City about a municipal service?
4. Where can residents find information about recreation programs?
5. What information is available about property taxes?

These are example test questions, not verified answers or claims about City services.

## 5. Important selection principle

Do not choose a model based solely on its benchmark ranking, popularity, or release announcement.

Run the same application-specific tests against the shortlisted candidates. Record quality, p95 latency, and cost per request.

## 6. Research sources

- https://www.llm.build/models
- https://axiomi.si/guides/open-weight-vs-open-source

Exact model versions, pricing, context windows and licences must be checked against the relevant provider documentation before implementation.

**Last reviewed:** December 16, 2026.
'@ | Set-Content research\model-comparison.md -Encoding utf8