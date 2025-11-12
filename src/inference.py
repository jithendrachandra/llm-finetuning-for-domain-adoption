from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

def infer(model_path, prompt):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    outputs = pipe(prompt, max_length=256)
    return outputs[0]['generated_text']
