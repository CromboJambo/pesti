fn main() {
    let path = std::env::args().nth(1).unwrap();
    let header = pesti_gguf::parser::parse_gguf(std::path::Path::new(&path)).unwrap();
    for t in header.tensors.iter() {
        println!("{} {:?}", t.name, t.shape);
    }
    eprintln!("total: {}", header.tensors.len());
}
