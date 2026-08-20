from openai import OpenAI
import os
import time
import uuid
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from monitoring.cost import count_tokens, estimate_cost
from monitoring.database import log_usage


class OpenRouterLLM:
    def __init__(self):
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")

        self.deployment = deployment
        self.provider = "AzureAIFoundry"

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    def generate(self, prompt, intent="general", question=None, retrieval_score=0.0):
        request_id = uuid.uuid4().hex[:16]
        start_time = time.time()

        response = self.client.responses.create(
            model=self.deployment,
            input=prompt,
        )

        latency_ms = (time.time() - start_time) * 1000.0
        answer = response.output_text

        # ---- Usage logging ----
        input_tokens = count_tokens(prompt, self.deployment)
        output_tokens = count_tokens(answer, self.deployment)
        total_tokens = input_tokens + output_tokens

        costs = estimate_cost(input_tokens, output_tokens, self.deployment)

        try:
            log_usage(
                {
                    "request_id": request_id,
                    "timestamp": datetime.utcnow().isoformat(),
                    "provider": self.provider,
                    "model": self.deployment,
                    "intent": intent,
                    "question": question or prompt[:200],
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "input_cost": costs["input_cost"],
                    "output_cost": costs["output_cost"],
                    "total_cost": costs["total_cost"],
                    "latency_ms": latency_ms,
                    "retrieval_score": retrieval_score,
                }
            )
        except Exception as log_error:
            print(f"[usage-log] failed: {log_error}")

        return answer