# Cell 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Cell 2: Load movie dataset
def load_movie_data():
    """Load and prepare movie dataset"""
    movies = {
        'title': [
            'The Shawshank Redemption', 'The Godfather', 'The Dark Knight', 'Pulp Fiction',
            'Forrest Gump', 'Inception', 'The Matrix', 'Goodfellas', 'Fight Club',
            'The Lord of the Rings: The Return of the King', 'Star Wars: Episode V',
            'Interstellar', 'The Silence of the Lambs', 'Saving Private Ryan',
            'The Green Mile', 'Schindler\'s List', 'The Prestige', 'The Departed',
            'Gladiator', 'The Lion King', 'Avengers: Endgame', 'Jurassic Park',
            'Titanic', 'Avatar', 'The Avengers', 'Spider-Man: No Way Home',
            'Joker', 'Parasite', 'La La Land', 'Whiplash', 'The Grand Budapest Hotel',
            'Moonlight', 'Get Out', 'A Quiet Place', 'Mad Max: Fury Road',
            'Blade Runner 2049', 'Arrival', 'The Martian', 'Gravity', 'Her',
            'The Social Network', 'The Wolf of Wall Street', 'Django Unchained',
            'Inglourious Basterds', 'The Revenant', 'Dunkirk', 'The Pianist',
            'Life is Beautiful', 'Cinema Paradiso', 'Amelie', 'The Breakfast Club',
            'Dead Poets Society', 'Good Will Hunting', 'A Beautiful Mind',
            'The Truman Show', 'Eternal Sunshine of the Spotless Mind', 'Ex Machina',
            'Lost in Translation', 'Before Sunrise', 'Casablanca', 'It\'s a Wonderful Life',
            'The Wizard of Oz', 'Singin\' in the Rain', '12 Angry Men', 'Psycho',
            'Rear Window', 'Vertigo', 'North by Northwest', 'Citizen Kane',
            'The Usual Suspects', 'Se7en', 'The Sixth Sense', 'Memento',
            'The Others', 'Shutter Island', 'Gone Girl', 'Prisoners',
            'Zodiac', 'Sicario', 'No Country for Old Men', 'There Will Be Blood',
            'The Big Lebowski', 'Fargo', 'Burn After Reading', 'O Brother, Where Art Thou?',
            'Toy Story', 'Finding Nemo', 'WALL-E', 'Up', 'Inside Out',
            'Coco', 'Ratatouille', 'Monsters, Inc.', 'The Incredibles',
            'Spirited Away', 'Princess Mononoke', 'Howl\'s Moving Castle', 'My Neighbor Totoro',
            'The Terminator', 'Terminator 2: Judgment Day', 'Alien', 'Aliens'
        ],
        'genre': [
            'Drama', 'Crime Drama', 'Action Thriller', 'Crime Drama',
            'Drama Romance', 'Sci-Fi Thriller', 'Sci-Fi Action', 'Crime Drama', 'Drama Thriller',
            'Fantasy Adventure', 'Sci-Fi Adventure',
            'Sci-Fi Drama', 'Thriller Horror', 'War Drama',
            'Drama Fantasy', 'Historical Drama', 'Mystery Thriller', 'Crime Thriller',
            'Action Drama', 'Animation Family', 'Action Adventure', 'Adventure Sci-Fi',
            'Romance Drama', 'Sci-Fi Adventure', 'Action Superhero', 'Action Superhero',
            'Drama Thriller', 'Drama Thriller', 'Musical Romance', 'Drama Music', 'Comedy Drama',
            'Drama', 'Horror Thriller', 'Horror Thriller', 'Action Sci-Fi',
            'Sci-Fi Mystery', 'Sci-Fi Drama', 'Sci-Fi Drama', 'Sci-Fi Thriller', 'Romance Sci-Fi',
            'Drama Biography', 'Comedy Drama Crime', 'Western Drama',
            'War Drama', 'Adventure Drama', 'War Drama', 'War Drama',
            'Comedy Drama War', 'Drama Romance', 'Romance Comedy', 'Drama Comedy',
            'Drama', 'Drama Romance', 'Drama Biography',
            'Comedy Drama', 'Romance Sci-Fi Drama', 'Sci-Fi Thriller',
            'Drama Romance', 'Romance Drama', 'Romance Drama', 'Drama',
            'Musical Fantasy', 'Musical Comedy', 'Drama', 'Horror Thriller',
            'Mystery Thriller', 'Mystery Thriller', 'Thriller', 'Thriller',
            'Mystery Crime', 'Crime Thriller', 'Mystery Thriller', 'Mystery Thriller',
            'Mystery Horror', 'Mystery Thriller', 'Mystery Thriller', 'Mystery Thriller',
            'Crime Mystery', 'Crime Thriller', 'Crime Thriller', 'Drama',
            'Comedy Crime', 'Crime Thriller', 'Comedy Crime', 'Comedy Adventure',
            'Animation Family', 'Animation Family', 'Animation Sci-Fi', 'Animation Family', 'Animation Family',
            'Animation Family', 'Animation Family', 'Animation Family', 'Animation Action',
            'Animation Fantasy', 'Animation Fantasy', 'Animation Fantasy', 'Animation Family',
            'Sci-Fi Action', 'Sci-Fi Action', 'Sci-Fi Horror', 'Sci-Fi Action'
        ],
        'rating': [
            9.3, 9.2, 9.0, 8.9, 8.8, 8.8, 8.7, 8.7, 8.8, 8.9, 8.7,
            8.6, 8.6, 8.6, 8.6, 8.9, 8.5, 8.5, 8.5, 8.5, 8.4, 8.1,
            7.8, 7.8, 8.0, 8.3, 8.4, 8.6, 8.0, 8.3, 8.1,
            7.4, 7.7, 7.5, 8.1, 8.0, 7.9, 8.0, 7.7, 8.0,
            7.7, 8.2, 8.4, 7.7, 8.0, 7.9, 8.5,
            8.6, 8.5, 8.3, 7.3, 8.1, 8.3, 8.2,
            8.1, 8.3, 7.6, 7.8, 8.6, 8.6,
            8.3, 8.2, 8.5, 8.2, 8.1, 8.3, 8.1, 8.8,
            8.5, 8.4, 8.6, 8.2, 8.1, 8.2, 7.9, 7.6,
            8.3, 7.1, 7.2, 7.6, 8.3, 8.0, 8.1, 8.0, 8.1,
            8.6, 8.4, 8.6, 8.3, 8.1, 8.4, 8.1, 8.0, 8.0,
            8.6, 8.4, 8.2, 8.2, 8.1, 8.0, 8.5, 8.6
        ],
        'year': [
            1994, 1972, 2008, 1994, 1994, 2010, 1999, 1990, 1999, 2003, 1980,
            2014, 1991, 1998, 1999, 1993, 2006, 2006, 2000, 1994, 2019, 1993,
            1997, 2009, 2012, 2021, 2019, 2019, 2016, 2014, 2014,
            2016, 2017, 2018, 2015, 2017, 2016, 2015, 2013, 2013,
            2010, 2013, 2012, 2009, 2015, 2017, 2002,
            1997, 1988, 2001, 1985, 1989, 1997, 2001,
            1998, 2004, 2015, 2003, 1995, 1942, 1946,
            1939, 1952, 1957, 1960, 1954, 1958, 1959, 1941,
            1995, 1995, 1999, 2000, 2001, 2010, 2014, 2013,
            2007, 2015, 2007, 2007, 1998, 1996, 2008, 2000,
            1995, 2003, 2008, 2009, 2015, 2017, 2007, 2001, 2004,
            2001, 1997, 2004, 1988, 1984, 1991, 1979, 1986
        ]
    }
    
    df = pd.DataFrame(movies)
    df['description'] = [
        'Two imprisoned men bond over years finding redemption through acts of common decency',
        'Aging patriarch transfers control of crime empire to reluctant son',
        'Batman must accept greatest test when Joker wreaks havoc on Gotham',
        'Lives of hitmen boxer gangster intertwine in tales of violence and redemption',
        'Alabama man perspective on presidencies Vietnam War and historical events',
        'Thief stealing corporate secrets given inverse task of planting idea',
        'Computer hacker learns true nature of reality and role in war',
        'Story of Henry Hill life in mob with wife and partners',
        'Insomniac office worker and soapmaker form underground fight club',
        'Gandalf and Aragorn lead against Sauron to help Frodo and Sam',
        'After defeat on Hoth Luke Skywalker begins Jedi training',
        'Explorers travel through wormhole attempting to ensure humanity survival',
        'FBI cadet needs help from cannibal killer to catch serial killer',
        'Soldiers go behind enemy lines to retrieve paratrooper after D-Day',
        'Death Row guards affected by black man accused of child murder',
        'Industrialist Oskar Schindler concerned for Jewish workforce in WWII Poland',
        'Two magicians engage in battle to create ultimate illusion after tragedy',
        'Undercover cop and mole attempt to identify each other in Irish gang',
        'Roman General seeks vengeance against corrupt emperor',
        'Lion prince targeted by bitter uncle who wants throne',
        'Avengers assemble to reverse Thanos actions and restore balance',
        'Paleontologist trapped when dinosaurs break free in theme park',
        'Aristocrat falls in love with poor artist aboard ill-fated ship',
        'Marine on Pandora torn between orders and protecting world',
        'Earth mightiest heroes stop Loki and alien army',
        'Spider-Man turns to Doctor Strange when identity revealed',
        'Mentally troubled comedian disregarded and mistreated by society',
        'Greed and class discrimination threaten symbiotic relationship',
        'Pianist and actress fall in love while pursuing careers in LA',
        'Young drummer enrolls at cut-throat music conservatory',
        'Writer encounters aging hotel owner who tells early years story',
        'Young man grapples with identity and sexuality through hardships',
        'Man visits girlfriend parents uneasiness turns into paranoia',
        'Family forced to live in silence hiding from monsters',
        'Woman rebels against tyrannical ruler in post-apocalyptic wasteland',
        'Blade Runner tracks down former Blade Runner after discovery',
        'Linguist communicates with alien lifeforms after spacecraft appear',
        'Astronaut stranded on Mars must find way to signal for help',
        'Astronauts survive after accident leaves them adrift in space',
        'Writer develops relationship with operating system designed for him',
        'Story of Mark Zuckerberg creating Facebook at Harvard',
        'Jordan Belfort rise to stock-broker and fall involving corruption',
        'Freed slave rescues wife from brutal plantation owner',
        'Plan to assassinate Nazi leaders by Jewish soldiers in WWII France',
        'Frontiersman fights for survival after being mauled by bear',
        'Allied soldiers surrounded by German Army during WWII',
        'Polish musician struggles to survive Warsaw ghetto destruction',
        'Father uses imagination to protect son in concentration camp',
        'Filmmaker recalls childhood falling in love with cinema',
        'Shy waitress decides to change lives of those around her',
        'Five students endure Saturday detention under power-hungry principal',
        'English teacher inspires students through poetry',
        'Genius janitor struggles to find identity at MIT',
        'Mathematician accepts secret cryptography work life turns nightmarish',
        'Insurance salesman discovers whole life is reality TV show',
        'Couple undergoes procedure to erase each other from memories',
        'Programmer evaluates human qualities of humanoid AI',
        'American woman and man connect during layover in Tokyo',
        'American man and French woman spend night together in Vienna',
        'Cafe owner struggles to help former lover and fugitive husband',
        'Angel shows businessman what life would be like if never existed',
        'Dorothy swept to magical land of Oz in tornado',
        'Silent film star romance threatened by decline of silent films',
        'Jury must decide if young man guilty beyond reasonable doubt',
        'Secretary checks into remote motel run by man under mother domination',
        'Photographer spies on neighbors convinced one committed murder',
        'Detective with acrophobia investigates strange activities',
        'Executive on run after mistaken for government agent',
        'Reporters uncover meaning of Charles Foster Kane final words',
        'Survivor tells twisted events of horrific gun battle on boat',
        'Detectives hunt serial killer using seven deadly sins',
        'Boy communicating with spirits seeks help from psychologist',
        'Man with memory loss attempts to track down wife murderer',
        'Woman with photosensitive children convinced home is haunted',
        'Marshal investigates disappearance from hospital for criminally insane',
        'Man with missing wife becomes focus of intense media circus',
        'Father takes matters into hands when daughter kidnapped',
        'Cartoonist becomes amateur detective obsessed with Zodiac Killer',
        'FBI agent enlisted to aid in escalating war against drugs',
        'Hunter stumbles upon drug deal gone wrong and takes money',
        'Story of family greed religion and oil prospector',
        'Slacker mistaken for millionaire and seeks restitution',
        'Car saleswoman scheme to pay debt goes awry',
        'CIA memoirs fall into hands of gym employees chaos ensues',
        'Escaped convicts search for treasure pursued by lawman',
        'Cowboy doll threatened when spaceman toy supplants him',
        'Clownfish sets out on journey to bring captured son home',
        'Waste-collecting robot embarks on space journey',
        'Man ties balloons to house to fulfill lifelong dream',
        'Riley emotions conflict on how best to navigate new city',
        'Miguel confronts family ban on music enters Land of Dead',
        'Rat who can cook makes alliance with kitchen worker',
        'Monsters scare children to power city but are afraid themselves',
        'Family of undercover superheroes forced into action',
        'Girl tries to save parents turned into pigs in mysterious world',
        'Young warrior fights to save forest from supernatural creatures',
        'Girl whisked to strange land must navigate moving castle',
        'Girls have adventures with wonderful wood spirits',
        'Cyborg sent back to kill woman whose son will lead humanity',
        'Cyborg must protect teenage son from advanced terminator',
        'Crew encounters deadly organism after mysterious transmission',
        'Ellen Ripley sent to re-establish contact with terraforming colony'
    ]
    
    # Create combined features for ML
    df['combined_features'] = df['genre'] + ' ' + df['description']
    
    return df

# Load the data
df = load_movie_data()
print(f"Loaded {len(df)} movies")
df.head()

# Cell 3: Build TF-IDF matrix and compute similarity
def compute_similarity_matrix(df):
    """Compute cosine similarity matrix using TF-IDF"""
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

cosine_sim = compute_similarity_matrix(df)
print(f"Similarity matrix shape: {cosine_sim.shape}")

# Cell 4: Get recommendations function
def get_recommendations(movie_title, df, cosine_sim, top_n=10):
    """Get movie recommendations based on content similarity"""
    # Get the index of the movie
    idx = df[df['title'] == movie_title].index[0]
    
    # Get pairwise similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort movies based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get top N similar movies (excluding the movie itself)
    sim_scores = sim_scores[1:top_n+1]
    
    # Get movie indices
    movie_indices = [i[0] for i in sim_scores]
    
    # Return top N most similar movies with similarity scores
    recommendations = df.iloc[movie_indices][['title', 'genre', 'rating', 'year']].copy()
    recommendations['similarity_score'] = [score[1] for score in sim_scores]
    recommendations['match_percentage'] = recommendations['similarity_score'] * 100
    
    return recommendations

# Cell 5: Example - Get recommendations for Inception
movie = "Inception"
recommendations = get_recommendations(movie, df, cosine_sim, top_n=10)

print(f"\n🎬 Top 10 movies similar to '{movie}':\n")
print(recommendations.to_string(index=False))

# Cell 6: Interactive recommendation (change movie name to test)
def recommend(movie_name, top_n=10):
    """Easy function to get recommendations"""
    if movie_name not in df['title'].values:
        print(f"Movie '{movie_name}' not found in database")
        print(f"\nAvailable movies containing '{movie_name}':")
        matches = df[df['title'].str.contains(movie_name, case=False)]
        if len(matches) > 0:
            for title in matches['title'].values:
                print(f"  - {title}")
        return None
    
    print(f"\n🎬 Recommendations for: {movie_name}")
    print("="*80)
    
    recs = get_recommendations(movie_name, df, cosine_sim, top_n)
    
    for i, row in recs.iterrows():
        print(f"\n{row.name}. {row['title']} ({row['year']})")
        print(f"   Genre: {row['genre']}")
        print(f"   Rating: ⭐ {row['rating']}/10")
        print(f"   Match: {row['match_percentage']:.1f}%")
    
    return recs

# Test it
recommend("The Matrix", top_n=5)

# Cell 7: Filter by genre
def movies_by_genre(genre_name):
    """Get top movies by genre"""
    filtered = df[df['genre'].str.contains(genre_name, case=False)].sort_values('rating', ascending=False)
    return filtered[['title', 'genre', 'rating', 'year']]

print("\n🎭 Top Sci-Fi movies:")
print(movies_by_genre("Sci-Fi").head(10).to_string(index=False))

# Cell 8: Dataset statistics
print("\n📊 Dataset Statistics:")
print(f"Total Movies: {len(df)}")
print(f"Unique Genres: {df['genre'].nunique()}")
print(f"Average Rating: {df['rating'].mean():.2f}")
print(f"Year Range: {df['year'].min()} - {df['year'].max()}")
print(f"\nTop 5 Genres:")
print(df['genre'].value_counts().head())
