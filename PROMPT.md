# Mandarin Learning Portal

## 1. Vision & Objectives

During my Mandarin lessons, I take handwritten notes on A4 sheets and receive exercises containing new vocabulary, expressions and other learning material.

I want to photograph these materials with my iPhone and have AI transform them into structured learning content with minimal manual effort.

This repository shall serve as the central source of truth for my continuously growing Mandarin learning material and provide an intuitive, web-based self-learning portal.

Learning materials include:

- Vocabulary
- Expressions
- Example sentences
- Audio
- Images, where appropriate

## 2. Technology & Repository Standards

- Angular SPA using the `@cynthion/ngx-formidable` library developed in the sibling repository.
- Use the sibling repository **EnerQi** as the reference for:
  - Tooling and configuration (VS Code, TypeScript, Angular, ESLint, Stylelint, Prettier, Markdownlint, etc.).
  - AI harness (`.claude` agents, skills, rules, MCP servers, etc.).
  - Documentation structure and relevant implementation and technical guidelines.
- Adopt and adapt relevant conventions rather than blindly copying them.
- Build and deploy to GitHub Pages using GitHub Actions.
- Preserve the repository's existing Anki compatibility and consider actively supporting it through the portal.

## 3. Learning Material & AI Processing

Establish a reliable, low-friction workflow for importing new learning materials after each lesson, governed by an appropriate AI harness.

The AI shall:

- Extract content from photographed handwritten notes and printed exercises.
- Clean up, structure, organize and categorize learning materials.
- Integrate new content into the existing learning material, avoiding duplicates.
- Generate 1–2 example sentences per vocabulary item, appropriate to its HSK level.
- Provide both Hanzi and Pinyin.
- Generate audio for vocabulary, expressions and example sentences.
- Generate meaningful, illustrative vocabulary images where appropriate, rather than icons. Reference the sibling project **Aicon-Studio** specifically for its approach to providing consistent art style, dimensions and other image generation requirements to a deployed AI model, not for its visual style.

Each learning entry shall retain its original lesson date to enable:

- Tracking the history of acquired learning material.
- Browsing and filtering by lesson or date range.
- Targeted repetition, e.g. reviewing vocabulary from the most recent lesson.

Consider:

- The simplest possible mobile ingestion workflow.
- Whether a backend is necessary.
- Azure AI Foundry for AI models, for which I can provide deployments and credentials.
- Optional integration with [Paperless-ngx](https://docs.paperless-ngx.com/) if its document management, OCR or API capabilities provide meaningful benefits.

## 4. Learning Portal

### Flashcards & Spaced Repetition

Provide an Anki-like learning experience:

- Present flashcards and encourage active recall before revealing the answer.
- Allow users to rate their recall performance after revealing the answer.
- Schedule repetitions based on learning performance.
- Support automatic audio playback of the learning item and its example sentences.

### Learning Settings

Provide easily accessible settings, including:

- Learning categories (word types, expressions, etc.).
- Pinyin and Hanzi preferences.
- HSK levels.
- Lessons, lesson dates and date ranges.
- Spaced repetition algorithm and parameters.
- Audio and autoplay preferences.

### UX/UI

- Research suitable UX patterns and information architecture before implementation.
- Provide an exceptionally clean, intuitive and distraction-free learning experience.
- Ensure controls are self-explanatory.
- Support responsive layouts for desktop, tablet and mobile.
- Support internationalization (English and Simplified Chinese).
- Make user documentation easily accessible.

## 5. Architecture & Open Questions

Evaluate suitable approaches and their trade-offs regarding:

- Learning material structure, metadata and storage.
- AI-assisted ingestion and processing.
- Static-first architecture versus backend services.
- Persistence of learning progress and settings across sessions.
- Synchronization across devices.
- Deployment, automation and operational complexity.
- Cost, maintainability, extensibility and security.

## 6. Future Considerations

These are not immediate implementation requirements but should inform architectural decisions without introducing unnecessary complexity:

- Native mobile application using Capacitor.
- Multi-user support and authentication.
- Subscription-based monetization using Stripe.

## 7. Documentation

### User Documentation

Keep user documentation short, simple, intuitive and easily accessible. Focus on practical workflows and essential information.

### Technical Documentation

Maintain comprehensive technical documentation covering:

- Architecture and technical decisions.
- AI harness and learning material processing rules.
- Sourcing, importing and maintaining learning materials.
- Anki compatibility.
- Development, configuration and deployment.

## 8. Discovery, Proposal & Preview

Before implementing the production application:

1. Inspect the existing repository and relevant sibling projects.
2. Research suitable technologies, architectural approaches, learning algorithms and UX patterns.
3. Evaluate viable alternatives, their trade-offs and feasibility.
4. Propose a recommended target architecture and phased implementation plan.
5. Create an interactive, standalone HTML artifact visualizing the architecture, workflows, alternatives and roadmap, allowing me to mix and match architectural decisions.
6. Provide an interactive UI prototype of the proposed learning portal.

Distinguish clearly between MVP requirements, optional enhancements and future extensions.

Prioritize simplicity, automation, maintainability and an excellent Mandarin learning experience. Avoid premature overengineering.

Obtain my feedback on the proposal before proceeding with production implementation.
