PYTHON ?= python

.PHONY: help ingest chunk index prepare chat evaluate clean test_retrieval

help:
	@echo "Available targets:"
	@echo "  make prepare   		# Run ingest, chunk, and index build"
	@echo "  make test_retrieval    # Test the retrieval system with sample queries"
	@echo "  make chat      		# Start interactive chat"
	@echo "  make evaluate  		# Run evaluation (requires artifact/test_cases.json)"
	@echo "  make clean     		# Remove generated artifacts"

ingest:
	$(PYTHON) ingest.py

chunk:
	$(PYTHON) chunk.py

index:
	$(PYTHON) build_index.py

prepare: ingest chunk index

chat:
	$(PYTHON) chat.py

evaluate:
	$(PYTHON) evaluate.py

clean:
	@echo "Removing generated artifacts..."
	rm -f artifact/extracted_pages.json \
	      artifact/chunks.json \
	      artifact/embeddings.npy \
	      artifact/faiss.index \
	      artifact/chunk_metadata.json \
	      artifact/evaluation_results.json \
	      artifact/evaluation_summary.json
