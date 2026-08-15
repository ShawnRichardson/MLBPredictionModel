# MLBPredictionModel
This personal project uses machine learning and data analysis to predict MLB game outcomes using a wide variety of features. The final decisions are cleaned up and output as a tool to aid sports betting decisions.

This project runs through the terminal but is coded to pull up a graphical user interface.

To run:
1. This is not needed, the program can run without it, but signing up for a free sports      betting market API key is recommended at https://the-odds-api.com

2. (In the terminal) export ODDS_API_KEY="<your API key>"
3. (In the terminal) python gui.py

4. Once the GUI is pulled up navigate to the Train / Backtest tab and run it.
5. Once that is complete, the program is ready to produce predictions. "Today's Slate", "Player Props", and "Top Bets" can all be executed. The "NRFI" tab requires a separate training session.

6. Train/Backtest should be updated bi weekly to produce the most accurate results. I've found training 3 seasons back provides the most accurate results balancing recent, relevant data with enough to train on.
