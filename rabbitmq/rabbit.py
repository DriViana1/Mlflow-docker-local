import pika

RABBIT_USER = 'adriviana'
RABBIT_PASSWORD = 'adriviana'

class RabbitBuffer:
    def __init__(self, queue_name='str') -> None:
        self.queue_name = queue_name

        self.credentials = pika.PlainCredentials(RABBIT_USER, RABBIT_PASSWORD)
        self.connection = pika.BlockingConnection(
            pika.ConnectionParameters(host='localhost', port=5672, credentials=self.credentials)
        )

        self.channel = self.connection.channel()
        self.queue = self.channel.queue_declare(queue=self.queue_name, durable=True)

    def produce(self, messages:list[str]):
        for message in messages:
            self.channel.basic_publish(
                exchange='',
                routing_key=self.queue_name,
                body=message,
                properties=pika.BasicProperties(delivery_mode=2)
            )
    
    def consume(self, num_messages:int):
        messages = []
        for _ in range(num_messages):
            method_frame, header_frame, body = self.channel.basic_get(queue=self.queue_name)
            if method_frame:
                messages.append(body)
                self.channel.basic_ack(method_frame.delivery_tag)
        
        return messages

buffer = RabbitBuffer(queue_name='test_queue')
#buffer.produce(['Hello','World'])
buffer.consume(2)





    


