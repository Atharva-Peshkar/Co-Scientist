import { initializeApp } from 'firebase/app'
import { getAuth, GoogleAuthProvider, signInWithPopup, signOut, onAuthStateChanged } from 'firebase/auth'

const firebaseConfig = {
  apiKey: "AIzaSyCeEz6J7YJLlEA3hOHOHi2CGRKahQ56gak",
  authDomain: "turing-os.firebaseapp.com",
  projectId: "turing-os",
  storageBucket: "turing-os.firebasestorage.app",
  messagingSenderId: "617350582591",
  appId: "1:617350582591:web:48e24138121768c4c2038a",
  measurementId: "G-1J0DXRD0RG",
}

const app = initializeApp(firebaseConfig)
const auth = getAuth(app)
const googleProvider = new GoogleAuthProvider()

export { auth, googleProvider, signInWithPopup, signOut, onAuthStateChanged }
