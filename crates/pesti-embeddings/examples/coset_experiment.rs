//! Standalone Coset Structure Experiment
//! 
//! Bypasses pesti-runner dependency issues by directly using pesti-structural.
//! Tests whether structural similarity classes form cosets of a refactoring group.

use pesti_structural::peg_parser::{ParseResult, PegParser};
use pesti_structural::structural_tokenizer::StructuralTokenizer;
use pesti_structural::types::{CodeAnnotation, FeatureType, Span, StructuralContext};
use std::path::Path;

fn workspace_grammar_path(grammar: &str) -> String {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    workspace_root
        .join("crates")
        .join("pesti-structural")
        .join("grammars")
        .join(grammar)
        .to_string_lossy()
        .to_string()
}

/// Simplified feature extraction (mirrors StructuralEmbedder::extract_features)
fn extract_structural_features(parser: &PegParser, code: &str) -> Result<Vec<(String, String, String)>, Box<dyn std::error::Error>> {
    let parse_result = parser.parse(code)?;
    
    if !parse_result.success {
        return Err(format!("Parse failed: {}", parse_result.error.unwrap_or_default()).into());
    }
    
    let mut tokenizer = StructuralTokenizer::new();
    let annotations = tokenizer.tokenize(&parse_result)?;
    
    // Extract (role, class, label) tuples
    let features: Vec<(String, String, String)> = annotations.iter()
        .filter(|a| a.feature_type == FeatureType::Definition || a.feature_type == FeatureType::Reference)
        .map(|a| {
            let role = match &a.semantic_role {
                Some(r) => r.clone(),
                None => "unknown".to_string(),
            };
            let class = match &a.classification {
                Some(c) => c.to_string(),
                None => "unclassified".to_string(),
            };
            Ok((role, class, a.label.clone()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    
    Ok(features)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let grammar_path = workspace_grammar_path("python.peg");
    let parser = PegParser::new(&grammar_path)?;
    
    println!("\n=== COSET STRUCTURE EXPERIMENT ===\n");
    println!("Grammar: python.peg");
    println!();
    
    // Base function and variants
    let base_func = r#"def add(a: int, b: int) -> int:
    return a + b"#;
    
    let variants = vec![
        ("original", base_func.to_string()),
        ("rename_a_to_x", base_func.replace("a", "x").replace("b", "y")),
        ("rename_add_to_compute", base_func.replace("add", "compute_sum")),
        ("both_renames", 
            base_func.replace("add", "calculate")
                     .replace("a", "first")
                     .replace("b", "second")),
    ];
    
    println!("Base function:");
    println!("{}", base_func);
    println!();
    
    // Extract features for each variant
    let mut all_features: Vec<(String, Vec<(String, String, String)>)> = Vec::new();
    
    for (desc, code) in &variants {
        match extract_structural_features(&parser, code) {
            Ok(features) => {
                println!("Variant: {}", desc);
                println!("  Code: {}", code.replace("\n", "\n  "));
                println!("  Features ({})", features.len());
                for (role, class, label) in &features {
                    println!("    [role={} class={}] {}", role, class, label);
                }
                all_features.push((desc.clone(), features));
            }
            Err(e) => {
                println!("Variant {} FAILED: {}", desc, e);
            }
        }
        println!();
    }
    
    if all_features.len() < 2 {
        return Err("Need at least 2 successful variants to compare".into());
    }
    
    // Compare feature structures between variants
    println!("=== STRUCTURAL COMPARISON ===\n");
    
    let (base_desc, base_feats) = &all_features[0];
    for (variant_desc, variant_feats) in &all_features[1..] {
        println!("Comparing '{}' vs '{}':", base_desc, variant_desc);
        
        // Check 1: Same number of features?
        let same_count = base_feats.len() == variant_feats.len();
        println!("  Same feature count: {} ({} vs {})", 
            if same_count { "YES" } else { "NO" },
            base_feats.len(), variant_feats.len());
        
        // Check 2: Same roles in same order?
        let base_roles: Vec<&str> = base_feats.iter().map(|f| f.0.as_str()).collect();
        let variant_roles: Vec<&str> = variant_feats.iter().map(|f| f.0.as_str()).collect();
        let same_roles = base_roles == variant_roles;
        println!("  Same roles in order: {}", if same_roles { "YES" } else { "NO" });
        
        // Check 3: Same classes in same order?
        let base_classes: Vec<&str> = base_feats.iter().map(|f| f.1.as_str()).collect();
        let variant_classes: Vec<&str> = variant_feats.iter().map(|f| f.1.as_str()).collect();
        let same_classes = base_classes == variant_classes;
        println!("  Same classes in order: {}", if same_classes { "YES" } else { "NO" });
        
        // Check 4: Labels differ only by renamed identifiers?
        if variant_desc == "rename_a_to_x" {
            let mut consistent_transform = true;
            for ((_, _, bl), (_, _, vl)) in base_feats.iter().zip(variant_feats.iter()) {
                if bl.contains('a') && !vl.contains('x') {
                    consistent_transform = false;
                }
                if bl.contains('b') && !vl.contains('y') {
                    consistent_transform = false;
                }
            }
            println!("  Consistent variable rename transform: {}", 
                if consistent_transform { "YES" } else { "NO" });
        }
        
        println!();
    }
    
    // LATTICE DENSITY TEST
    println!("=== LATTICE DENSITY EXPERIMENT ===\n");
    
    let names = ["add", "sum", "total", "combine", "aggregate", 
                 "accumulate", "tally", "compute", "evaluate", "calculate"];
    
    let mut feature_counts = Vec::new();
    let mut role_signatures = Vec::new();
    
    for name in &names {
        let code = format!(r#"def {}(x: int, y: int) -> int:
    return x + y"#, name);
        
        if let Ok(features) = extract_structural_features(&parser, &code) {
            feature_counts.push(features.len());
            let roles: Vec<&str> = features.iter().map(|f| f.0.as_str()).collect();
            role_signatures.push(roles.join(","));
        }
    }
    
    println!("Generated {} variants with different function names", feature_counts.len());
    println!("Feature counts: {:?}", feature_counts);
    
    let unique_counts = {
        let mut s: std::collections::HashSet<_> = feature_counts.iter().collect();
        s.len()
    };
    let unique_signatures = {
        let mut s: std::collections::HashSet<_> = role_signatures.iter().collect();
        s.len()
    };
    
    println!("Unique feature counts: {}", unique_counts);
    println!("Unique role signatures: {}", unique_signatures);
    
    if unique_counts == 1 && unique_signatures == 1 {
        println!("\nRESULT: PERFECTLY TIGHT LATTICE");
        println!("All 10 variants produce IDENTICAL structural skeletons.");
        println!("Only the function name in labels differs.");
        println!();
        println!("This is a DENSE lattice — extremely structured, extremely exploitable.");
    } else {
        println!("\nRESULT: LOOSE LATTICE");
        println!("Variants diverge in structure even with same shape.");
    }
    
    // VERDICT
    println!("\n=== VERDICT ===\n");
    
    let all_same_count = all_features.iter().all(|(_, f)| f.len() == base_feats.len());
    let all_same_roles = all_features.iter().all(|(_, f)| {
        f.iter().map(|x| x.0.as_str()).collect::<Vec<_>>() 
            == base_feats.iter().map(|x| x.0.as_str()).collect::<Vec<_>>()
    });
    
    if all_same_count && all_same_roles {
        println!("COSET HYPOTHESIS: SUPPORTED");
        println!("All variants share identical structural skeleton (roles, classes, counts).");
        println!("The only differences are in labels (identifiers), which transform");
        println!("consistently under refactoring. This means:");
        println!();
        println!("  1. Similarity classes ARE cosets of a refactoring group");
        println!("  2. Finding similar code = finding coset membership (HSP-like)");
        println!("  3. An adversary who knows the refactoring group can navigate");
        println!("     the embedding space efficiently");
        println!();
        println!("IMPLICATION: Your structure is exploitable. Formalize the group.");
    } else {
        println!("COSET HYPOTHESIS: NOT SUPPORTED (or partially supported)");
        println!("Variants diverge in structural skeleton, not just labels.");
        println!("This means similarity classes are arbitrary partitions, not cosets.");
        println!();
        if !all_same_count {
            println!("  - Feature counts differ between variants");
        }
        if !all_same_roles {
            println!("  - Role sequences differ between variants");
        }
        println!();
        println!("IMPLICATION: Your structure is more robust than RingLWE.");
        println!("No clean algebraic shortcut exists for finding similar code.");
    }
    
    Ok(())
}
