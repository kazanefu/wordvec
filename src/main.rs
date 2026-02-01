use anyhow::{Context, Result};
use candle_core::Device;
use hf_hub::{Repo, api::sync::Api};
use std::io::{self, Write};
use tokenizers::Tokenizer;

fn main() -> Result<()> {
    // 1. Download model and tokenizer
    println!("Downloading model files from Hugging Face...");
    let api = Api::new()?;
    let repo = api.repo(Repo::model(
        "sentence-transformers/all-MiniLM-L6-v2".to_string(),
    ));

    let model_path = repo.get("model.safetensors")?;
    let tokenizer_path = repo.get("tokenizer.json")?;

    // 2. Load tokenizer
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Tokenizer loading error: {}", e))?;

    // 3. Load embedding matrix
    println!("Loading embedding matrix...");
    let device = Device::Cpu;
    let weights = candle_core::safetensors::load(model_path, &device)?;

    // In MiniLM-L6-v2, the embedding matrix is usually named "embeddings.word_embeddings.weight"
    let embedding_matrix = weights
        .get("embeddings.word_embeddings.weight")
        .context("Could not find word embeddings in model file")?
        .clone();

    let (vocab_size, hidden_size) = embedding_matrix.dims2()?;
    println!(
        "Loaded embedding matrix: {} tokens, {} dimensions.",
        vocab_size, hidden_size
    );

    loop {
        print!("\nEnter a token to inspect (or 'exit' to quit): ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let word = input.trim();

        if word == "exit" {
            break;
        }

        if word.is_empty() {
            continue;
        }

        // 4. Tokenize and get ID
        let encoding = tokenizer
            .encode(word, false)
            .map_err(|e| anyhow::anyhow!("Tokenization error: {}", e))?;

        let ids = encoding.get_ids();
        if ids.is_empty() {
            println!("Could not tokenize '{}'", word);
            continue;
        }

        // Use the first token if multiple are generated (e.g. for subwords)
        let target_id = ids[0];
        let target_token = tokenizer
            .id_to_token(target_id)
            .unwrap_or_else(|| "unknown".to_string());

        println!("Target Token: '{}' (ID: {})", target_token, target_id);

        // 5. Get the target vector
        let target_vector = embedding_matrix.get(target_id as usize)?;

        // Print raw values (first 10 and last 10 as sample)
        let vec_data: Vec<f32> = target_vector.to_vec1()?;
        println!(
            "Embedding values (first 10): {:?}",
            &vec_data[..10.min(vec_data.len())]
        );

        // 6. Calculate Cosine Similarity
        // Similarity = (A . B) / (||A|| * ||B||)
        // For efficiency, we can normalize ALL vectors first, then just do dot product.

        println!("Calculating similarities...");

        // Normalize the target vector
        let target_norm = target_vector.sqr()?.sum_all()?.sqrt()?;
        let target_vector_normed = target_vector.broadcast_div(&target_norm)?;

        // Normalize the entire matrix
        let matrix_sqr_sum = embedding_matrix.sqr()?.sum_keepdim(1)?;
        let matrix_norm = matrix_sqr_sum.sqrt()?;
        let matrix_normed = embedding_matrix.broadcast_div(&matrix_norm)?;

        // Calculate dot products (similarities)
        let similarities =
            matrix_normed.matmul(&target_vector_normed.reshape((hidden_size, 1))?)?;
        let similarities_vec: Vec<f32> = similarities.flatten_all()?.to_vec1()?;

        // 7. Get top 100
        let mut similarity_scores: Vec<(u32, f32)> = similarities_vec
            .into_iter()
            .enumerate()
            .map(|(i, s)| (i as u32, s))
            .collect();

        // Sort by similarity descending
        similarity_scores
            .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        println!("\nTop 100 most similar tokens:");
        println!("{:<5} {:<20} {:<10}", "Rank", "Token", "Similarity");
        println!("{}", "-".repeat(35));

        let mut count = 0;
        for (id, score) in similarity_scores.iter() {
            let token = tokenizer
                .id_to_token(*id)
                .unwrap_or_else(|| "[UNK]".to_string());

            // Skip the target token itself
            if token == target_token {
                continue;
            }

            // Skip [unused] tokens
            if token.contains("[unused]") {
                continue;
            }

            count += 1;
            println!("{:<5} {:<20} {:.4}", count, token, score);

            if count >= 100 {
                break;
            }
        }
    }

    Ok(())
}
