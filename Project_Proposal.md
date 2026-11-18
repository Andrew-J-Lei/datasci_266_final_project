## **DATASCI 266 Project Proposal: Can a Language Model Text Like Me? Comparing Personalization Methods for Individual Conversational Style**

**Plan**

I plan on building a language generation model that will reply to text messages in my personal style and compare four approaches: an unpersonalized LLM (baseline), few-shot prompting with my real messages, retrieval of my most similar past replies, and a LoRA fine-tune of a small open model.

**Importance and challenge**

This project compares how a model behaves when it learns personal style from examples in its prompt versus from updates to its weights. Prior work compares in-context learning and fine-tuning on benchmark tasks, but less is known about how they differ on a subtle, perceptual target like one person's style: which habits each captures, where each fails, and whether people notice. The task is challenging because style lives in features like length, punctuation, slang, and emoji, which is often on an individual person basis. This instance will be learned from a small, noisy, single-author corpus.

**Data**

My exported text message history, split by conversation into training and held-out test sets. Other people's messages serve only as context and stay private.

**Evaluation**

Friends, family, and strangers will see a held-out conversation with four shuffled replies, mine and three from different models, and pick the one they think is mine. Random chance is 25%, so detection near 25% means successful imitation. How often judges pick each model shows which is most convincing. I will also test whether people who know me find my reply more often.

**Algorithms**

Hugging Face Transformers and PEFT for LoRA, sentence embeddings for retrieval, and scikit-learn for the classifier. Good implementations exist for all components.

**References**

* Zhang, S., et al. (2018). Personalizing Dialogue Agents: I have a dog, do you have pets too? *ACL 2018\.*  
* Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022\.*  
* Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS 2020\.*  
* Clark, E., et al. (2021). All That's 'Human' Is Not Gold: Evaluating Human Evaluation of Generated Text. *ACL 2021\.*  
* Jakesch, M., Hancock, J. T., and Naaman, M. (2023). Human heuristics for AI-generated language are flawed. *PNAS.*  
* Mosbach et al. (2023), Few-shot Fine-tuning vs. In-context Learning: A Fair Comparison and Evaluation. *ACL 2023\.*

