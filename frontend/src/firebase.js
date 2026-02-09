import { initializeApp } from 'firebase/app'
import { getAuth, GoogleAuthProvider, signInWithPopup, signOut, onAuthStateChanged } from 'firebase/auth'

const firebaseConfig = {
  apiKey: "AIzaSyBOtRIhDfneU6k-qqhPXr-5yPJx9E0l694",
  authDomain: "axion-orbital.firebaseapp.com",
  projectId: "axion-orbital",
  storageBucket: "axion-orbital.firebasestorage.app",
  messagingSenderId: "141732582455",
  appId: "1:141732582455:web:fa63d3ebe23cb0de6fdbb2",
  measurementId: "G-9RQ0GX0WMZ",
}

const app = initializeApp(firebaseConfig)
const auth = getAuth(app)
const googleProvider = new GoogleAuthProvider()

export { auth, googleProvider, signInWithPopup, signOut, onAuthStateChanged }
