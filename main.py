from app import make_agent


def main():
    agent = make_agent()
    while True:
        text = input("User (exit to quit): ")
        if text.strip().lower() == "exit":
            break
        print(agent.run(text))


if __name__ == "__main__":
    main()
