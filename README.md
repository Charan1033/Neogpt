# NeoGPT - Google-Powered AI Assistant

A production-ready AI assistant that combines GPT-style language models with live web search and RAG capabilities.

## Features

- 🤖 **GPT-Style Language Model**: Decoder-only transformer architecture
- 🔍 **Web Search**: Google, DuckDuckGo, and Bing integration
- 📄 **Intelligent Web Scraping**: Extract clean text from any webpage
- 🔄 **RAG Pipeline**: Hybrid retrieval with semantic and keyword search
- 📊 **Vector Storage**: FAISS-based vector database
- 💾 **Conversation Memory**: Short-term and long-term memory
- 🔐 **Authentication**: JWT-based auth ready for production
- 🐳 **Docker Support**: Easy deployment with Docker

## Architecture

```
neogpt/
├── api/            # FastAPI routes and schemas
├── backend/        # FastAPI application
├── config/         # Configuration management
├── database/       # SQLite with SQLAlchemy
├── embeddings/     # Embedding generation and caching
├── memory/         # Short-term and long-term memory
├── models/         # GPT model implementation
├── rag/            # RAG pipeline with reranking
├── scraper/        # Web scraping utilities
├── search/         # Search providers
├── tokenizer/      # BPE tokenizer
├── training/       # Training pipeline
├── frontend/       # React/Next.js UI
├── utils/          # Utilities and helpers
└── tests/          # Unit and integration tests
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/neogpt/neogpt.git
cd neogpt

# Install dependencies
pip install -e .
```

### Configuration

Copy and edit the configuration file:

```bash
cp config/settings.yaml config/settings.local.yaml
# Edit config/settings.local.yaml
```

### Running the API Server

```bash
# Start the FastAPI server
python -m uvicorn backend.main:app --reload

# Or run directly
python backend/main.py
```

The API will be available at `http://localhost:8000`.

### Using Docker

```bash
# Build and run with Docker Compose
docker-compose up -d

# Or build the image
docker build -t neogpt .
docker run -p 8000:8000 neogpt
```

## API Usage

### Chat

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is the latest news in AI?",
    "search_enabled": true,
    "stream": true
  }'
```

### Search

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "artificial intelligence news",
    "num_results": 10
  }'
```

### WebSocket Chat

```javascript
const ws = new WebSocket('ws://localhost:8000/api/v1/ws/chat/1');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(data);
};
ws.send(JSON.stringify({ message: "Hello!" }));
```

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

```bash
black .
isort .
```

## Project Components

### Search System
- Multi-provider support (Google, DuckDuckGo, Bing)
- Result caching and deduplication
- Safe search filtering

### Web Scraper
- HTML text extraction
- Ad and navigation removal
- PDF and YouTube transcript support
- Parallel scraping

### Tokenizer
- BPE encoding/decoding
- HuggingFace compatibility
- Batch processing

### Embeddings
- Sentence-transformers integration
- Batch processing
- Disk caching

### RAG Pipeline
- Hybrid retrieval (vector + keyword)
- Cross-encoder reranking
- Context compression

### Language Model
- GPT architecture
- Multiple decoding strategies
- Checkpoint management

### Training
- Mixed precision
- Gradient checkpointing
- Distributed training ready

## Configuration

See `config/settings.yaml` for all available options:

- Database settings
- Model configuration
- Search providers
- RAG parameters
- Memory settings
- Rate limiting

## Deployment

### Local Development

```bash
pip install -e ".[dev]"
python backend/main.py
```

### Production

```bash
# Build Docker image
docker build -t neogpt:latest .

# Run container
docker run -d \
  -p 8000:8000 \
  -v ./data:/app/data \
  -e AUTH_SECRET_KEY=your-secret-key \
  neogpt:latest
```

### Cloud Deployment

The application is designed for easy cloud deployment on:
- Google Cloud Run
- AWS ECS/Fargate
- Azure Container Instances
- Any Kubernetes cluster

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.
