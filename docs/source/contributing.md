# Contributing to uubed

Thanks for your interest in contributing to uubed. Here's how to get started.

## Project Structure

The project spans several repositories:

- **uubed** (main): Coordination and documentation
- **uubed-rs**: Rust implementation
- **uubed-py**: Python bindings
- **uubed-docs**: Documentation

## Getting Started

### 1. Fork and Clone

Fork the relevant repository and clone it locally:

```bash
git clone https://github.com/YOUR_USERNAME/uubed.git
cd uubed
```

### 2. Set Up Development Environment

#### For Python Development (uubed-py):

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -e ".[dev]"
```

#### For Rust Development (uubed-rs):

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Build the project
cargo build --release

# Run tests
cargo test
```

### 3. Make Your Changes

1. Create a new branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

1. Make your changes following the coding standards

1. Write or update tests

1. Update documentation if needed

### 4. Run Tests

#### Python:

```bash
uvx hatch test
# or
pytest tests/
```

#### Rust:

```bash
cargo test
cargo clippy
```

## Coding Standards

### Python Code Style

- Follow PEP 8
- Use type hints
- Max line length: 100 characters
- Add docstrings for public functions

Example:

```python
def encode_embedding(
    data: np.ndarray,
    method: str = "eq64"
) -> str:
    """
    Encode an embedding vector to a position-safe string.
    
    Args:
        data: The embedding vector to encode
        method: Encoding method to use
        
    Returns:
        Position-safe encoded string
    """
    ...
```

### Rust Code Style

- Follow standard Rust formatting
- Run `cargo fmt` before committing
- Add documentation comments

Example:

```rust
/// Encode bytes using Q64 position-safe encoding
/// 
/// # Arguments
/// * `data` - The bytes to encode
/// 
/// # Returns
/// The encoded string
pub fn q64_encode(data: &[u8]) -> String {
    // Implementation
}
```

## Testing

### Writing Tests

Add tests for new features:

```python
# Python test example
def test_new_feature():
    result = new_feature(input_data)
    assert result == expected_output
```

```rust
// Rust test example
#[test]
fn test_new_feature() {
    let result = new_feature(&input_data);
    assert_eq!(result, expected_output);
}
```

### Performance Benchmarks

When adding performance-critical code:

1. Add benchmarks to track performance
1. Compare with existing implementations
1. Document performance characteristics

## Documentation

### Code Documentation

- All public APIs must have docstrings/doc comments
- Include examples in documentation
- Explain complex algorithms

### User Documentation

- Update relevant .md files in docs/
- Add examples for new features
- Update the API reference

## Pull Request Process

1. **Before submitting:**

   - Ensure all tests pass
   - Run linters and formatters
   - Update documentation
   - Add entry to CHANGELOG.md

1. **PR Description:**

   - Clearly describe the changes
   - Reference related issues
   - Include benchmark results if relevant

1. **Review Process:**

   - Address feedback promptly
   - Keep PRs focused
   - Be patient

## Reporting Issues

When reporting issues:

1. Search existing issues first
1. Use issue templates
1. Provide:
   - Clear description
   - Minimal reproducible example
   - System information
   - Error messages/tracebacks

## Development Workflow

### For Cross-Repository Changes

If your change affects multiple repositories:

1. Create branches in all affected repos
1. Submit PRs in dependency order (rs → py → docs)
1. Link related PRs in descriptions

### Release Process

Releases follow semantic versioning:

- MAJOR: Breaking API changes
- MINOR: New features, backward compatible
- PATCH: Bug fixes

## Community

- Be respectful and inclusive
- Follow the Code of Conduct
- Help others in discussions
- Share your use cases

## Getting Help

- GitHub Discussions for questions
- Issues for bugs/features
- Development chat (if available)

Thanks for contributing to uubed.
